"""Observed-history operand provenance for exact G6I9C gap sites.

This contract intersects one exact missing-operand census with one authenticated
pre-root indirect-target binding.  It records only sites and destinations that
were actually observed through the binding's exact registry paths.  It emits no
``IndirectSiteRule`` and grants no completeness, confinement, or authority.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
import time
from typing import NoReturn

from .forward_edge_live_decoder import ObjectRelativeLocation
from .forward_edge_missing_operand_census import (
    MissingOperandCensus,
    MissingOperandDisposition,
)
from .forward_edge_pre_root_indirect import (
    ExactIndirectOperand,
    PreRootIndirectCaptureRegistry,
    PreRootIndirectTargetBinding,
)


SCHEMA_VERSION = 1
BACKEND = "observed-history-missing-operand-provenance-x86_64-v1"
MAX_CANONICAL_BYTES = 4 * 1024 * 1024
_TOKEN = object()
_FALSE_FLAGS = (
    "independent_rules_emitted",
    "target_inference_performed",
    "registry_coverage_complete",
    "natural_history_bound",
    "global_history_bound",
    "gap_free_history",
    "independent_indirect_rules_complete",
    "boundary_reachability_complete",
    "exact_span_parity_bound",
    "complete_decoder_graph",
    "confinement_complete",
    "verifier_authority",
    "rollout_authority",
    "test_evolution_authority",
)


class ObservedOperandProvenanceError(RuntimeError):
    """Exact source validation or observed-history intersection failed."""


def _fail(message: str) -> NoReturn:
    raise ObservedOperandProvenanceError(message)


def _deadline(value: float | None) -> float | None:
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise ValueError("deadline_monotonic must be finite")
    result = float(value)
    if time.monotonic() >= result:
        _fail("observed operand provenance deadline expired")
    return result


def _check(deadline: float | None) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        _fail("observed operand provenance deadline expired")


def _canonical_bytes(value: object, deadline: float | None = None) -> bytes:
    encoder = json.JSONEncoder(
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    result = bytearray()
    try:
        for ordinal, chunk in enumerate(encoder.iterencode(value)):
            if ordinal % 256 == 0:
                _check(deadline)
            raw = chunk.encode("ascii")
            if len(raw) > MAX_CANONICAL_BYTES - len(result):
                _fail("observed operand provenance exceeds byte capacity")
            result.extend(raw)
    except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
        raise ObservedOperandProvenanceError(
            "observed operand provenance is not canonical JSON"
        ) from exc
    _check(deadline)
    return bytes(result)


@dataclass(frozen=True, order=True, slots=True)
class ObservedOperandProvenanceDisposition:
    """One G6I9C gap with exact operand and observed-history destinations."""

    site: ObjectRelativeLocation
    terminator: str
    family: str
    operand: ExactIndirectOperand
    observed_targets: tuple[ObjectRelativeLocation, ...]
    observed_path_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        if (
            type(self.site) is not ObjectRelativeLocation
            or self.terminator not in {"call_indirect", "jump_indirect"}
            or self.family not in {
                "register_operand",
                "base_index_memory_operand",
                "rip_relative_memory_operand",
            }
            or type(self.operand) is not ExactIndirectOperand
            or self.operand.terminator != self.terminator
            or type(self.observed_targets) is not tuple
            or not self.observed_targets
            or any(
                type(target) is not ObjectRelativeLocation
                for target in self.observed_targets
            )
            or self.observed_targets != tuple(sorted(set(self.observed_targets)))
            or type(self.observed_path_ids) is not tuple
            or not self.observed_path_ids
            or any(type(path_id) is not int or path_id < 0 for path_id in self.observed_path_ids)
            or self.observed_path_ids != tuple(sorted(set(self.observed_path_ids)))
        ):
            raise ValueError("observed operand provenance row is malformed")

    def canonical_payload(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "family": self.family,
            "observed_path_ids": list(self.observed_path_ids),
            "observed_targets": [
                target.canonical_payload() for target in self.observed_targets
            ],
            "operand": self.operand.canonical_payload(),
            "site": self.site.canonical_payload(),
            "terminator": self.terminator,
        }


def _object_identities(
    census: MissingOperandCensus,
) -> tuple[tuple[int, str, str], ...]:
    snapshots = census._source._snapshots
    identities = tuple(
        (row.object_index, row.canonical_path, row.elf_sha256)
        for row in snapshots
    )
    if tuple(row[0] for row in identities) != tuple(range(len(identities))):
        _fail("missing operand census object identities are not contiguous")
    return identities


def _components(
    census: MissingOperandCensus,
    registry: PreRootIndirectCaptureRegistry,
    binding: PreRootIndirectTargetBinding,
    deadline: float | None,
) -> tuple[
    bytes,
    bytes,
    bytes,
    tuple[tuple[int, str, str], ...],
    tuple[ObservedOperandProvenanceDisposition, ...],
]:
    if type(census) is not MissingOperandCensus:
        raise TypeError("census must be one exact MissingOperandCensus")
    if type(registry) is not PreRootIndirectCaptureRegistry:
        raise TypeError("registry must be one exact PreRootIndirectCaptureRegistry")
    if type(binding) is not PreRootIndirectTargetBinding:
        raise TypeError("binding must be one exact PreRootIndirectTargetBinding")
    census_bytes = census.canonical_bytes(deadline)
    registry_bytes = registry.canonical_bytes()
    binding_bytes = _canonical_bytes(binding.canonical_payload(), deadline)
    identities = _object_identities(census)
    if (
        registry.object_identities != identities
        or binding.registry_sha256 != registry.registry_sha256
        or binding.site_graph_sha256 != registry.site_graph_sha256
        or binding.path_binding_sha256 != registry.path_binding_sha256
        or binding.runtime_operand_values_observed is not True
        or binding.exact_operand_values_bound is not True
        or binding.indirect_target_history_bound is not True
        or binding.live_collector_provenance_bound is not False
        or binding.gap_free_history is not False
        or binding.confinement_complete is not False
        or binding.verifier_authority is not False
        or binding.rollout_authority is not False
        or binding.non_authoritative is not True
    ):
        _fail("observed operand provenance source lineage differs")
    observed_site_ids = frozenset(binding.indirect_site_ids)
    observed_path_ids = frozenset(binding.indirect_path_ids)
    if (
        not observed_site_ids
        or not observed_path_ids
        or max(observed_site_ids) >= len(registry.sites)
    ):
        _fail("observed operand provenance binding coverage is malformed")

    registry_site_ids: dict[ObjectRelativeLocation, list[int]] = {}
    for site_id, site in enumerate(registry.sites):
        registry_site_ids.setdefault(site.location, []).append(site_id)
    routes_by_site: dict[int, list[object]] = {}
    for route in registry.routes:
        if route.path_id in observed_path_ids:
            routes_by_site.setdefault(route.indirect_site_id, []).append(route)
    if set(routes_by_site) != set(observed_site_ids):
        _fail("observed site and path coverage differ")

    rows: list[ObservedOperandProvenanceDisposition] = []
    for ordinal, gap in enumerate(census.dispositions):
        if ordinal % 64 == 0:
            _check(deadline)
        candidate_ids = registry_site_ids.get(gap.site, [])
        exact_ids = [
            site_id
            for site_id in candidate_ids
            if registry.sites[site_id].operand == gap.operand
            and registry.sites[site_id].operand.terminator == gap.terminator
        ]
        observed_ids = [
            site_id for site_id in exact_ids if site_id in observed_site_ids
        ]
        observed_candidate_ids = [
            site_id for site_id in candidate_ids if site_id in observed_site_ids
        ]
        if observed_candidate_ids and not observed_ids:
            _fail("observed registry operand differs from the census gap")
        if len(observed_ids) > 1:
            _fail("one census gap matched multiple observed operand sites")
        if not observed_ids:
            continue
        site_id = observed_ids[0]
        routes = routes_by_site.get(site_id, [])
        if (
            not routes
            or any(
                not 0 <= route.target_location.object_index < len(identities)
                for route in routes
            )
        ):
            _fail("observed operand routes differ from the census gap")
        rows.append(ObservedOperandProvenanceDisposition(
            gap.site,
            gap.terminator,
            gap.family,
            gap.operand,
            tuple(sorted({route.target_location for route in routes})),
            tuple(sorted({route.path_id for route in routes})),
        ))
    result = tuple(sorted(rows))
    if len({row.site for row in result}) != len(result):
        _fail("observed operand provenance contains duplicate gap sites")
    return census_bytes, registry_bytes, binding_bytes, identities, result


def _family_counts(
    rows: tuple[ObservedOperandProvenanceDisposition, ...],
) -> dict[str, int]:
    return {
        family: sum(row.family == family for row in rows)
        for family in (
            "register_operand",
            "base_index_memory_operand",
            "rip_relative_memory_operand",
        )
    }


@dataclass(frozen=True, slots=True, init=False)
class ObservedOperandProvenanceInventory:
    """Factory-minted observed subset of one exact G6I9C gap census."""

    missing_operand_census_sha256: str
    missing_operand_census_content_sha256: str
    registry_sha256: str
    binding_sha256: str
    site_graph_sha256: str
    path_binding_sha256: str
    object_identities: tuple[tuple[int, str, str], ...]
    dispositions: tuple[ObservedOperandProvenanceDisposition, ...]
    observed_gap_count: int
    remaining_gap_count: int
    observed_register_operand_count: int
    observed_base_index_memory_operand_count: int
    observed_rip_relative_memory_operand_count: int
    remaining_register_operand_count: int
    remaining_base_index_memory_operand_count: int
    remaining_rip_relative_memory_operand_count: int
    exact_gap_census_bound: bool
    exact_operand_values_bound: bool
    indirect_target_history_bound: bool
    observed_history_subset_bound: bool
    non_authoritative: bool
    schema_version: int
    backend: str
    inventory_sha256: str
    independent_rules_emitted: bool
    target_inference_performed: bool
    registry_coverage_complete: bool
    natural_history_bound: bool
    global_history_bound: bool
    gap_free_history: bool
    independent_indirect_rules_complete: bool
    boundary_reachability_complete: bool
    exact_span_parity_bound: bool
    complete_decoder_graph: bool
    confinement_complete: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    _census: MissingOperandCensus = field(repr=False, compare=False)
    _registry: PreRootIndirectCaptureRegistry = field(repr=False, compare=False)
    _binding: PreRootIndirectTargetBinding = field(repr=False, compare=False)
    _source_states: tuple[bytes, bytes, bytes] = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        census: MissingOperandCensus,
        registry: PreRootIndirectCaptureRegistry,
        binding: PreRootIndirectTargetBinding,
        components: tuple[object, ...],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("ObservedOperandProvenanceInventory is builder-minted")
        census_bytes, registry_bytes, binding_bytes, identities, rows = components
        family_counts = _family_counts(rows)
        values: dict[str, object] = {
            "missing_operand_census_sha256": hashlib.sha256(census_bytes).hexdigest(),
            "missing_operand_census_content_sha256": census.census_sha256,
            "registry_sha256": registry.registry_sha256,
            "binding_sha256": binding.binding_sha256,
            "site_graph_sha256": registry.site_graph_sha256,
            "path_binding_sha256": registry.path_binding_sha256,
            "object_identities": identities,
            "dispositions": rows,
            "observed_gap_count": len(rows),
            "remaining_gap_count": census.missing_site_count - len(rows),
            "observed_register_operand_count": family_counts["register_operand"],
            "observed_base_index_memory_operand_count": family_counts[
                "base_index_memory_operand"
            ],
            "observed_rip_relative_memory_operand_count": family_counts[
                "rip_relative_memory_operand"
            ],
            "remaining_register_operand_count": (
                census.register_operand_count - family_counts["register_operand"]
            ),
            "remaining_base_index_memory_operand_count": (
                census.base_index_memory_operand_count
                - family_counts["base_index_memory_operand"]
            ),
            "remaining_rip_relative_memory_operand_count": (
                census.rip_relative_memory_operand_count
                - family_counts["rip_relative_memory_operand"]
            ),
            "exact_gap_census_bound": True,
            "exact_operand_values_bound": True,
            "indirect_target_history_bound": True,
            "observed_history_subset_bound": True,
            "non_authoritative": True,
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            "inventory_sha256": "",
            **{name: False for name in _FALSE_FLAGS},
            "_census": census,
            "_registry": registry,
            "_binding": binding,
            "_source_states": (census_bytes, registry_bytes, binding_bytes),
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(
            self,
            "inventory_sha256",
            hashlib.sha256(self._unsigned_bytes()).hexdigest(),
        )

    def _payload(self) -> dict[str, object]:
        return {
            "backend": self.backend,
            "binding_sha256": self.binding_sha256,
            "counts": {
                "observed_base_index_memory_operand": (
                    self.observed_base_index_memory_operand_count
                ),
                "observed_gaps": self.observed_gap_count,
                "observed_register_operand": self.observed_register_operand_count,
                "observed_rip_relative_memory_operand": (
                    self.observed_rip_relative_memory_operand_count
                ),
                "remaining_base_index_memory_operand": (
                    self.remaining_base_index_memory_operand_count
                ),
                "remaining_gaps": self.remaining_gap_count,
                "remaining_register_operand": self.remaining_register_operand_count,
                "remaining_rip_relative_memory_operand": (
                    self.remaining_rip_relative_memory_operand_count
                ),
            },
            "dispositions": [row.canonical_payload() for row in self.dispositions],
            "flags": {
                "exact_gap_census_bound": self.exact_gap_census_bound,
                "exact_operand_values_bound": self.exact_operand_values_bound,
                "indirect_target_history_bound": self.indirect_target_history_bound,
                "non_authoritative": self.non_authoritative,
                "observed_history_subset_bound": self.observed_history_subset_bound,
                **{name: getattr(self, name) for name in _FALSE_FLAGS},
            },
            "inventory_sha256": self.inventory_sha256,
            "missing_operand_census_content_sha256": (
                self.missing_operand_census_content_sha256
            ),
            "missing_operand_census_sha256": self.missing_operand_census_sha256,
            "object_identities": [list(row) for row in self.object_identities],
            "path_binding_sha256": self.path_binding_sha256,
            "registry_sha256": self.registry_sha256,
            "schema_version": self.schema_version,
            "site_graph_sha256": self.site_graph_sha256,
        }

    def _unsigned_bytes(self, deadline: float | None = None) -> bytes:
        payload = self._payload()
        payload["inventory_sha256"] = ""
        return _canonical_bytes(payload, deadline)

    def canonical_bytes(self, deadline_monotonic: float | None = None) -> bytes:
        deadline = _deadline(deadline_monotonic)
        current = _components(self._census, self._registry, self._binding, deadline)
        family_counts = _family_counts(self.dispositions)
        if (
            current[:3] != self._source_states
            or current[3] != self.object_identities
            or current[4] != self.dispositions
            or self.missing_operand_census_sha256
            != hashlib.sha256(current[0]).hexdigest()
            or self.missing_operand_census_content_sha256
            != self._census.census_sha256
            or self.registry_sha256 != self._registry.registry_sha256
            or self.binding_sha256 != self._binding.binding_sha256
            or self.site_graph_sha256 != self._registry.site_graph_sha256
            or self.path_binding_sha256 != self._registry.path_binding_sha256
            or self.observed_gap_count != len(self.dispositions)
            or self.remaining_gap_count
            != self._census.missing_site_count - self.observed_gap_count
            or self.observed_register_operand_count
            != family_counts["register_operand"]
            or self.observed_base_index_memory_operand_count
            != family_counts["base_index_memory_operand"]
            or self.observed_rip_relative_memory_operand_count
            != family_counts["rip_relative_memory_operand"]
            or self.remaining_register_operand_count
            != self._census.register_operand_count
            - family_counts["register_operand"]
            or self.remaining_base_index_memory_operand_count
            != self._census.base_index_memory_operand_count
            - family_counts["base_index_memory_operand"]
            or self.remaining_rip_relative_memory_operand_count
            != self._census.rip_relative_memory_operand_count
            - family_counts["rip_relative_memory_operand"]
            or any(getattr(self, name) is not False for name in _FALSE_FLAGS)
            or self.exact_gap_census_bound is not True
            or self.exact_operand_values_bound is not True
            or self.indirect_target_history_bound is not True
            or self.observed_history_subset_bound is not True
            or self.non_authoritative is not True
            or self.schema_version != SCHEMA_VERSION
            or self.backend != BACKEND
            or self.inventory_sha256
            != hashlib.sha256(self._unsigned_bytes(deadline)).hexdigest()
        ):
            _fail("observed operand provenance inventory is stale or forged")
        return _canonical_bytes(self._payload(), deadline)

    def digest(self, deadline_monotonic: float | None = None) -> str:
        return hashlib.sha256(self.canonical_bytes(deadline_monotonic)).hexdigest()

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("ObservedOperandProvenanceInventory cannot be serialized")


def bind_observed_operand_provenance(
    census: MissingOperandCensus,
    registry: PreRootIndirectCaptureRegistry,
    binding: PreRootIndirectTargetBinding,
    *,
    deadline_monotonic: float | None = None,
) -> ObservedOperandProvenanceInventory:
    """Bind only authenticated observed-history routes intersecting G6I9C gaps."""

    deadline = _deadline(deadline_monotonic)
    components = _components(census, registry, binding, deadline)
    return ObservedOperandProvenanceInventory(
        _TOKEN,
        census,
        registry,
        binding,
        components,
    )


__all__ = [
    "BACKEND",
    "SCHEMA_VERSION",
    "ObservedOperandProvenanceDisposition",
    "ObservedOperandProvenanceError",
    "ObservedOperandProvenanceInventory",
    "bind_observed_operand_provenance",
]
