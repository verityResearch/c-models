"""Exact observability census for every G6I10A missing-operand gap.

This contract classifies each exact G6I9C gap as authenticated-observed,
registry-planned-but-unobserved, or absent from the current route registry.  It
retains one exact :class:`ObservedOperandProvenanceInventory`, emits no target
rule, and grants no history completeness or authority.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
import time
from typing import NoReturn

from .forward_edge_live_decoder import ObjectRelativeLocation
from .forward_edge_observed_operand_provenance import (
    ObservedOperandProvenanceInventory,
)
from .forward_edge_pre_root_indirect import ExactIndirectOperand


SCHEMA_VERSION = 1
BACKEND = "missing-operand-observability-census-x86_64-v1"
REGISTRY_CLOSURE_BACKEND = (
    "missing-operand-registry-observation-closure-x86_64-v1"
)
MAX_CANONICAL_BYTES = 4 * 1024 * 1024
OBSERVED = "observed_history_bound"
PLANNED_UNOBSERVED = "registry_planned_unobserved"
ABSENT = "absent_from_registry"
_STATUSES = (OBSERVED, PLANNED_UNOBSERVED, ABSENT)
_FAMILIES = (
    "register_operand",
    "base_index_memory_operand",
    "rip_relative_memory_operand",
)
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
_TOKEN = object()


class MissingOperandObservabilityError(RuntimeError):
    """The retained G6I10A source or its observability census is stale."""


def _fail(message: str) -> NoReturn:
    raise MissingOperandObservabilityError(message)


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
        _fail("missing operand observability deadline expired")
    return result


def _check(deadline: float | None) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        _fail("missing operand observability deadline expired")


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
                _fail("missing operand observability exceeds byte capacity")
            result.extend(raw)
    except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
        raise MissingOperandObservabilityError(
            "missing operand observability is not canonical JSON"
        ) from exc
    _check(deadline)
    return bytes(result)


@dataclass(frozen=True, order=True, slots=True)
class MissingOperandObservabilityDisposition:
    """One exact gap and whether the current registry can observe it."""

    site: ObjectRelativeLocation
    terminator: str
    family: str
    operand: ExactIndirectOperand
    status: str
    registry_site_id: int | None

    def __post_init__(self) -> None:
        if (
            type(self.site) is not ObjectRelativeLocation
            or self.terminator not in {"call_indirect", "jump_indirect"}
            or self.family not in _FAMILIES
            or type(self.operand) is not ExactIndirectOperand
            or self.operand.terminator != self.terminator
            or self.status not in _STATUSES
            or (
                self.status == ABSENT
                and self.registry_site_id is not None
            )
            or (
                self.status != ABSENT
                and (
                    type(self.registry_site_id) is not int
                    or self.registry_site_id < 0
                )
            )
        ):
            raise ValueError("missing operand observability row is malformed")

    def canonical_payload(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "family": self.family,
            "operand": self.operand.canonical_payload(),
            "registry_site_id": self.registry_site_id,
            "site": self.site.canonical_payload(),
            "status": self.status,
            "terminator": self.terminator,
        }


def _components(
    source: ObservedOperandProvenanceInventory,
    deadline: float | None,
) -> tuple[bytes, tuple[MissingOperandObservabilityDisposition, ...]]:
    if type(source) is not ObservedOperandProvenanceInventory:
        raise TypeError(
            "source must be one exact ObservedOperandProvenanceInventory"
        )
    source_bytes = source.canonical_bytes(deadline)
    census = source._census
    registry = source._registry
    binding = source._binding
    observed_site_ids = frozenset(binding.indirect_site_ids)
    observed_by_site = {row.site: row for row in source.dispositions}
    registry_by_location: dict[ObjectRelativeLocation, list[int]] = {}
    for site_id, site in enumerate(registry.sites):
        registry_by_location.setdefault(site.location, []).append(site_id)

    rows: list[MissingOperandObservabilityDisposition] = []
    for ordinal, gap in enumerate(census.dispositions):
        if ordinal % 64 == 0:
            _check(deadline)
        candidate_ids = registry_by_location.get(gap.site, [])
        exact_ids = [
            site_id
            for site_id in candidate_ids
            if registry.sites[site_id].operand == gap.operand
            and registry.sites[site_id].operand.terminator == gap.terminator
        ]
        if candidate_ids and not exact_ids:
            _fail("registry operand differs from the exact census gap")
        if len(exact_ids) > 1:
            _fail("one census gap matched multiple registry operand sites")
        registry_site_id = exact_ids[0] if exact_ids else None
        if registry_site_id is None:
            status = ABSENT
        elif registry_site_id in observed_site_ids:
            status = OBSERVED
        else:
            status = PLANNED_UNOBSERVED
        observed = observed_by_site.get(gap.site)
        if (
            (status == OBSERVED) != (observed is not None)
            or (
                observed is not None
                and (
                    observed.terminator != gap.terminator
                    or observed.family != gap.family
                    or observed.operand != gap.operand
                )
            )
        ):
            _fail("observability differs from the retained observed inventory")
        rows.append(MissingOperandObservabilityDisposition(
            gap.site,
            gap.terminator,
            gap.family,
            gap.operand,
            status,
            registry_site_id,
        ))
    result = tuple(sorted(rows))
    if (
        len(result) != census.missing_site_count
        or len({row.site for row in result}) != len(result)
        or sum(row.status == OBSERVED for row in result)
        != source.observed_gap_count
    ):
        _fail("missing operand observability census is incomplete")
    return source_bytes, result


def _status_family_counts(
    rows: tuple[MissingOperandObservabilityDisposition, ...],
) -> tuple[tuple[str, int, int, int], ...]:
    return tuple(
        (
            status,
            sum(
                row.status == status and row.family == "register_operand"
                for row in rows
            ),
            sum(
                row.status == status
                and row.family == "base_index_memory_operand"
                for row in rows
            ),
            sum(
                row.status == status
                and row.family == "rip_relative_memory_operand"
                for row in rows
            ),
        )
        for status in _STATUSES
    )


@dataclass(frozen=True, slots=True, init=False)
class MissingOperandObservabilityCensus:
    """Factory-minted coverage disposition for every exact G6I9C gap."""

    source_inventory_sha256: str
    source_inventory_content_sha256: str
    dispositions: tuple[MissingOperandObservabilityDisposition, ...]
    missing_site_count: int
    observed_history_bound_count: int
    registry_planned_unobserved_count: int
    absent_from_registry_count: int
    status_family_counts: tuple[tuple[str, int, int, int], ...]
    exact_observability_census_complete: bool
    registry_site_plan_bound: bool
    observed_history_subset_bound: bool
    non_authoritative: bool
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
    schema_version: int
    backend: str
    census_sha256: str
    _source: ObservedOperandProvenanceInventory = field(
        repr=False, compare=False
    )
    _source_bytes: bytes = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        source: ObservedOperandProvenanceInventory,
        components: tuple[object, ...],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("MissingOperandObservabilityCensus is builder-minted")
        source_bytes, rows = components
        status_family_counts = _status_family_counts(rows)
        values: dict[str, object] = {
            "source_inventory_sha256": hashlib.sha256(source_bytes).hexdigest(),
            "source_inventory_content_sha256": source.inventory_sha256,
            "dispositions": rows,
            "missing_site_count": len(rows),
            "observed_history_bound_count": sum(
                row.status == OBSERVED for row in rows
            ),
            "registry_planned_unobserved_count": sum(
                row.status == PLANNED_UNOBSERVED for row in rows
            ),
            "absent_from_registry_count": sum(
                row.status == ABSENT for row in rows
            ),
            "status_family_counts": status_family_counts,
            "exact_observability_census_complete": True,
            "registry_site_plan_bound": True,
            "observed_history_subset_bound": True,
            "non_authoritative": True,
            **{name: False for name in _FALSE_FLAGS},
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            "census_sha256": "",
            "_source": source,
            "_source_bytes": source_bytes,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(
            self,
            "census_sha256",
            hashlib.sha256(self._unsigned_bytes()).hexdigest(),
        )

    def _payload(self) -> dict[str, object]:
        return {
            "backend": self.backend,
            "census_sha256": self.census_sha256,
            "counts": {
                "absent_from_registry": self.absent_from_registry_count,
                "missing_sites": self.missing_site_count,
                "observed_history_bound": self.observed_history_bound_count,
                "registry_planned_unobserved": (
                    self.registry_planned_unobserved_count
                ),
            },
            "dispositions": [row.canonical_payload() for row in self.dispositions],
            "flags": {
                "exact_observability_census_complete": (
                    self.exact_observability_census_complete
                ),
                "non_authoritative": self.non_authoritative,
                "observed_history_subset_bound": (
                    self.observed_history_subset_bound
                ),
                "registry_site_plan_bound": self.registry_site_plan_bound,
                **{name: getattr(self, name) for name in _FALSE_FLAGS},
            },
            "schema_version": self.schema_version,
            "source_inventory_content_sha256": (
                self.source_inventory_content_sha256
            ),
            "source_inventory_sha256": self.source_inventory_sha256,
            "status_family_counts": [
                list(row) for row in self.status_family_counts
            ],
        }

    def _unsigned_bytes(self, deadline: float | None = None) -> bytes:
        payload = self._payload()
        payload["census_sha256"] = ""
        return _canonical_bytes(payload, deadline)

    def _canonical_bundle(
        self,
        deadline: float | None,
    ) -> tuple[bytes, bytes]:
        source_bytes, rows = _components(self._source, deadline)
        if (
            source_bytes != self._source_bytes
            or self.source_inventory_sha256
            != hashlib.sha256(source_bytes).hexdigest()
            or self.source_inventory_content_sha256
            != self._source.inventory_sha256
            or rows != self.dispositions
            or self.missing_site_count != len(self.dispositions)
            or self.observed_history_bound_count
            != sum(row.status == OBSERVED for row in self.dispositions)
            or self.registry_planned_unobserved_count
            != sum(row.status == PLANNED_UNOBSERVED for row in self.dispositions)
            or self.absent_from_registry_count
            != sum(row.status == ABSENT for row in self.dispositions)
            or sum((
                self.observed_history_bound_count,
                self.registry_planned_unobserved_count,
                self.absent_from_registry_count,
            ))
            != self.missing_site_count
            or self.status_family_counts
            != _status_family_counts(self.dispositions)
            or self.exact_observability_census_complete is not True
            or self.registry_site_plan_bound is not True
            or self.observed_history_subset_bound is not True
            or self.non_authoritative is not True
            or any(getattr(self, name) is not False for name in _FALSE_FLAGS)
            or self.schema_version != SCHEMA_VERSION
            or self.backend != BACKEND
            or self.census_sha256
            != hashlib.sha256(self._unsigned_bytes(deadline)).hexdigest()
        ):
            _fail("missing operand observability census is stale or forged")
        return source_bytes, _canonical_bytes(self._payload(), deadline)

    def canonical_bundle_bytes(
        self,
        deadline_monotonic: float | None = None,
    ) -> tuple[bytes, bytes]:
        """Return the exact validated source inventory and census bytes."""

        return self._canonical_bundle(_deadline(deadline_monotonic))

    def canonical_bytes(self, deadline_monotonic: float | None = None) -> bytes:
        return self.canonical_bundle_bytes(deadline_monotonic)[1]

    def digest(self, deadline_monotonic: float | None = None) -> str:
        return hashlib.sha256(self.canonical_bytes(deadline_monotonic)).hexdigest()

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("MissingOperandObservabilityCensus cannot be serialized")


@dataclass(frozen=True, slots=True, init=False)
class MissingOperandRegistryObservationClosure:
    """Proof that every gap planned by the retained registry was observed."""

    source_census_sha256: str
    source_census_content_sha256: str
    missing_site_count: int
    observed_history_bound_count: int
    absent_from_registry_count: int
    current_registry_gap_observation_complete: bool
    registry_absence_bound: bool
    non_authoritative: bool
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
    schema_version: int
    backend: str
    closure_sha256: str
    _source: MissingOperandObservabilityCensus = field(
        repr=False, compare=False
    )
    _source_bytes: bytes = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        source: MissingOperandObservabilityCensus,
        source_bytes: bytes,
    ) -> None:
        if token is not _TOKEN:
            raise TypeError(
                "MissingOperandRegistryObservationClosure is builder-minted"
            )
        if (
            source.registry_planned_unobserved_count != 0
            or source.observed_history_bound_count
            + source.absent_from_registry_count
            != source.missing_site_count
            or source.exact_observability_census_complete is not True
            or source.registry_site_plan_bound is not True
        ):
            _fail("retained registry still has unobserved planned gaps")
        values: dict[str, object] = {
            "source_census_sha256": hashlib.sha256(source_bytes).hexdigest(),
            "source_census_content_sha256": source.census_sha256,
            "missing_site_count": source.missing_site_count,
            "observed_history_bound_count": (
                source.observed_history_bound_count
            ),
            "absent_from_registry_count": source.absent_from_registry_count,
            "current_registry_gap_observation_complete": True,
            "registry_absence_bound": True,
            "non_authoritative": True,
            **{name: False for name in _FALSE_FLAGS},
            "schema_version": SCHEMA_VERSION,
            "backend": REGISTRY_CLOSURE_BACKEND,
            "closure_sha256": "",
            "_source": source,
            "_source_bytes": source_bytes,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(
            self,
            "closure_sha256",
            hashlib.sha256(self._unsigned_bytes()).hexdigest(),
        )

    def _payload(self) -> dict[str, object]:
        return {
            "backend": self.backend,
            "closure_sha256": self.closure_sha256,
            "counts": {
                "absent_from_registry": self.absent_from_registry_count,
                "missing_sites": self.missing_site_count,
                "observed_history_bound": self.observed_history_bound_count,
                "registry_planned_unobserved": 0,
            },
            "flags": {
                "current_registry_gap_observation_complete": (
                    self.current_registry_gap_observation_complete
                ),
                "non_authoritative": self.non_authoritative,
                "registry_absence_bound": self.registry_absence_bound,
                **{name: getattr(self, name) for name in _FALSE_FLAGS},
            },
            "schema_version": self.schema_version,
            "source_census_content_sha256": (
                self.source_census_content_sha256
            ),
            "source_census_sha256": self.source_census_sha256,
        }

    def _unsigned_bytes(self, deadline: float | None = None) -> bytes:
        payload = self._payload()
        payload["closure_sha256"] = ""
        return _canonical_bytes(payload, deadline)

    def canonical_chain_bytes(
        self,
        deadline_monotonic: float | None = None,
    ) -> tuple[bytes, bytes, bytes]:
        """Return the exact inventory, observability, and closure bytes."""

        deadline = _deadline(deadline_monotonic)
        inventory_bytes, source_bytes = self._source.canonical_bundle_bytes(
            deadline
        )
        if (
            source_bytes != self._source_bytes
            or self.source_census_sha256
            != hashlib.sha256(source_bytes).hexdigest()
            or self.source_census_content_sha256
            != self._source.census_sha256
            or self._source.registry_planned_unobserved_count != 0
            or self.missing_site_count != self._source.missing_site_count
            or self.observed_history_bound_count
            != self._source.observed_history_bound_count
            or self.absent_from_registry_count
            != self._source.absent_from_registry_count
            or self.observed_history_bound_count
            + self.absent_from_registry_count
            != self.missing_site_count
            or self.current_registry_gap_observation_complete is not True
            or self.registry_absence_bound is not True
            or self.non_authoritative is not True
            or any(getattr(self, name) is not False for name in _FALSE_FLAGS)
            or self.schema_version != SCHEMA_VERSION
            or self.backend != REGISTRY_CLOSURE_BACKEND
            or self.closure_sha256
            != hashlib.sha256(self._unsigned_bytes(deadline)).hexdigest()
        ):
            _fail("missing operand registry observation closure is stale or forged")
        return inventory_bytes, source_bytes, _canonical_bytes(
            self._payload(), deadline
        )

    def canonical_bytes(self, deadline_monotonic: float | None = None) -> bytes:
        return self.canonical_chain_bytes(deadline_monotonic)[2]

    def digest(self, deadline_monotonic: float | None = None) -> str:
        return hashlib.sha256(self.canonical_bytes(deadline_monotonic)).hexdigest()

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError(
            "MissingOperandRegistryObservationClosure cannot be serialized"
        )


def bind_missing_operand_observability(
    source: ObservedOperandProvenanceInventory,
    *,
    deadline_monotonic: float | None = None,
) -> MissingOperandObservabilityCensus:
    """Classify every exact gap by current authenticated route observability."""

    deadline = _deadline(deadline_monotonic)
    return MissingOperandObservabilityCensus(
        _TOKEN,
        source,
        _components(source, deadline),
    )


def bind_registry_observation_closure(
    source: MissingOperandObservabilityCensus,
    *,
    deadline_monotonic: float | None = None,
) -> MissingOperandRegistryObservationClosure:
    """Bind the narrow fact that no current-registry gap is unobserved."""

    if type(source) is not MissingOperandObservabilityCensus:
        raise TypeError(
            "source must be one exact MissingOperandObservabilityCensus"
        )
    deadline = _deadline(deadline_monotonic)
    source_bytes = source.canonical_bytes(deadline)
    return MissingOperandRegistryObservationClosure(
        _TOKEN,
        source,
        source_bytes,
    )


__all__ = [
    "ABSENT",
    "BACKEND",
    "OBSERVED",
    "PLANNED_UNOBSERVED",
    "REGISTRY_CLOSURE_BACKEND",
    "SCHEMA_VERSION",
    "MissingOperandObservabilityCensus",
    "MissingOperandObservabilityDisposition",
    "MissingOperandObservabilityError",
    "MissingOperandRegistryObservationClosure",
    "bind_missing_operand_observability",
    "bind_registry_observation_closure",
]
