"""Root-observed resolver provenance for G6I10C registry-absent RIP gaps.

This diagnostic joins the exact current-registry observation closure to G6H's
stopped-root IFUNC/IRELATIVE inventory.  It records exact-site and same-slot
resolver candidates without promoting either to an independent rule.  A root
snapshot proves neither resolver causality nor post-root slot immutability.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
import time
from typing import NoReturn

from .forward_edge_live_decoder import ObjectRelativeLocation
from .forward_edge_missing_operand_observability import (
    ABSENT,
    MissingOperandRegistryObservationClosure,
)
from .forward_edge_runtime_resolver_candidates import (
    RuntimeResolverCandidate,
    RuntimeResolverCandidateInventory,
    RuntimeResolverDisposition,
)


SCHEMA_VERSION = 1
BACKEND = "missing-rip-root-resolver-provenance-x86_64-v1"
MAX_CANONICAL_BYTES = 2 * 1024 * 1024
_MATCH_KINDS = (
    "exact_site_candidate",
    "same_slot_candidate",
    "source_site_absent_candidate",
    "unmatched",
)
_FALSE_FLAGS = (
    "resolver_causality_bound",
    "slot_immutability_bound",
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
_DIGEST_FIELDS = (
    "source_closure_sha256",
    "resolver_inventory_sha256",
    "boundary_index_sha256",
    "inventory_sha256",
)
_COUNT_FIELDS = (
    "absent_rip_site_count",
    "exact_site_candidate_count",
    "same_slot_candidate_count",
    "source_site_absent_candidate_count",
    "unmatched_count",
    "ifunc_candidate_count",
    "irelative_candidate_count",
    "root_observed_target_count",
)
_TOKEN = object()
_UINT64_MAX = (1 << 64) - 1


class MissingRipResolverProvenanceError(RuntimeError):
    """The G6I10C/G6H join is malformed, stale, or inconsistent."""


def _fail(message: str) -> NoReturn:
    raise MissingRipResolverProvenanceError(message)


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
        _fail("missing RIP resolver provenance deadline expired")
    return result


def _check(deadline: float | None) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        _fail("missing RIP resolver provenance deadline expired")


def _canonical(value: object, deadline: float | None = None) -> bytes:
    encoder = json.JSONEncoder(
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    result = bytearray()
    try:
        for ordinal, chunk in enumerate(encoder.iterencode(value)):
            if ordinal % 128 == 0:
                _check(deadline)
            raw = chunk.encode("ascii")
            if len(raw) > MAX_CANONICAL_BYTES - len(result):
                _fail("missing RIP resolver provenance exceeds byte capacity")
            result.extend(raw)
    except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
        raise MissingRipResolverProvenanceError(
            "missing RIP resolver provenance is not canonical JSON"
        ) from exc
    _check(deadline)
    return bytes(result)


@dataclass(frozen=True, order=True, slots=True)
class MissingRipResolverProvenanceDisposition:
    """One registry-absent RIP gap and any exact G6H resolver provenance."""

    site: ObjectRelativeLocation
    terminator: str
    slot_virtual_address: int
    match_kind: str
    resolver_family: str | None
    relocation_sha256: str | None
    source_site: ObjectRelativeLocation | None
    resolver: ObjectRelativeLocation | None
    target: ObjectRelativeLocation | None

    def __post_init__(self) -> None:
        matched = self.match_kind != "unmatched"
        if (
            type(self.site) is not ObjectRelativeLocation
            or self.terminator not in {"call_indirect", "jump_indirect"}
            or type(self.slot_virtual_address) is not int
            or not 0 <= self.slot_virtual_address <= _UINT64_MAX
            or self.match_kind not in _MATCH_KINDS
            or matched
            != all(
                value is not None
                for value in (
                    self.resolver_family,
                    self.relocation_sha256,
                    self.resolver,
                    self.target,
                )
            )
            or (
                self.resolver_family is not None
                and self.resolver_family
                not in {"ifunc_definition", "irelative_addend"}
            )
            or (
                self.relocation_sha256 is not None
                and (
                    type(self.relocation_sha256) is not str
                    or len(self.relocation_sha256) != 64
                    or any(
                        character not in "0123456789abcdef"
                        for character in self.relocation_sha256
                    )
                )
            )
            or (
                self.source_site is not None
                and type(self.source_site) is not ObjectRelativeLocation
            )
            or (
                self.resolver is not None
                and type(self.resolver) is not ObjectRelativeLocation
            )
            or (
                self.target is not None
                and type(self.target) is not ObjectRelativeLocation
            )
            or (
                self.match_kind == "exact_site_candidate"
                and self.source_site != self.site
            )
            or (
                self.match_kind == "same_slot_candidate"
                and (self.source_site is None or self.source_site == self.site)
            )
            or (
                self.match_kind == "source_site_absent_candidate"
                and self.source_site is not None
            )
            or (
                self.match_kind == "unmatched"
                and any(
                    value is not None
                    for value in (
                        self.resolver_family,
                        self.relocation_sha256,
                        self.source_site,
                        self.resolver,
                        self.target,
                    )
                )
            )
        ):
            raise ValueError("missing RIP resolver disposition is malformed")

    def canonical_payload(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "match_kind": self.match_kind,
            "relocation_sha256": self.relocation_sha256,
            "resolver": (
                None if self.resolver is None else self.resolver.canonical_payload()
            ),
            "resolver_family": self.resolver_family,
            "site": self.site.canonical_payload(),
            "slot_virtual_address": self.slot_virtual_address,
            "source_site": (
                None
                if self.source_site is None
                else self.source_site.canonical_payload()
            ),
            "target": (
                None if self.target is None else self.target.canonical_payload()
            ),
            "terminator": self.terminator,
        }


def _candidate_row(
    site: ObjectRelativeLocation,
    terminator: str,
    slot: int,
    candidate: RuntimeResolverCandidate,
    match_kind: str,
) -> MissingRipResolverProvenanceDisposition:
    candidate.__post_init__()
    if candidate.slot_virtual_address != slot:
        _fail("resolver candidate slot differs from exact RIP operand")
    if match_kind == "exact_site_candidate" and (
        candidate.site != site or candidate.terminator != terminator
    ):
        _fail("exact-site resolver candidate differs from its RIP gap")
    if match_kind == "same_slot_candidate" and candidate.site == site:
        _fail("same-slot resolver candidate reused the exact RIP site")
    return MissingRipResolverProvenanceDisposition(
        site,
        terminator,
        slot,
        match_kind,
        candidate.family,
        candidate.relocation_sha256,
        candidate.site,
        candidate.resolver,
        candidate.target,
    )


def _components(
    closure: MissingOperandRegistryObservationClosure,
    resolver_inventory: RuntimeResolverCandidateInventory,
    deadline: float | None,
) -> tuple[
    bytes,
    bytes,
    tuple[MissingRipResolverProvenanceDisposition, ...],
]:
    if type(closure) is not MissingOperandRegistryObservationClosure:
        raise TypeError("closure must be one exact G6I10C closure")
    if type(resolver_inventory) is not RuntimeResolverCandidateInventory:
        raise TypeError("resolver_inventory must be one exact G6H inventory")
    _inventory_bytes, census_bytes, closure_bytes = closure.canonical_chain_bytes(
        deadline
    )
    resolver_bytes = resolver_inventory.canonical_bytes(deadline)
    census = closure._source
    missing_census = census._source._census
    if (
        closure.current_registry_gap_observation_complete is not True
        or closure.non_authoritative is not True
        or census.registry_planned_unobserved_count != 0
        or resolver_inventory.boundary_index_sha256
        != missing_census.boundary_index_sha256
        or resolver_inventory.root_stopped_control_values_bound is not True
        or resolver_inventory.resolver_causality_bound is not False
        or resolver_inventory.slot_immutability_bound is not False
    ):
        _fail("G6I10C/G6H lineage or authority boundary differs")

    by_site: dict[ObjectRelativeLocation, RuntimeResolverCandidate] = {}
    by_slot: dict[tuple[int, int], RuntimeResolverCandidate] = {}
    for candidate in resolver_inventory.candidates:
        candidate.__post_init__()
        slot_key = (candidate.site.object_index, candidate.slot_virtual_address)
        if candidate.site in by_site or slot_key in by_slot:
            _fail("G6H candidates duplicate a site or slot")
        by_site[candidate.site] = candidate
        by_slot[slot_key] = candidate

    absent_by_slot: dict[
        tuple[int, int], RuntimeResolverDisposition
    ] = {}
    for disposition in resolver_inventory.dispositions:
        disposition.__post_init__()
        if disposition.outcome != "source_site_absent":
            continue
        key = (disposition.object_index, disposition.destination)
        if key in absent_by_slot:
            _fail("G6H source-absent resolver slots are duplicated")
        absent_by_slot[key] = disposition

    rows: list[MissingRipResolverProvenanceDisposition] = []
    for ordinal, gap in enumerate(census.dispositions):
        if ordinal % 64 == 0:
            _check(deadline)
        if gap.status != ABSENT or gap.family != "rip_relative_memory_operand":
            continue
        operand = gap.operand
        instruction_end = (
            gap.site.virtual_address + operand.instruction_size
        )
        slot = instruction_end + operand.displacement
        if (
            operand.operand_kind != "memory"
            or operand.rip_relative is not True
            or not 0 <= instruction_end <= _UINT64_MAX
            or not 0 <= slot <= _UINT64_MAX
        ):
            _fail("registry-absent RIP row has malformed operand geometry")
        candidate = by_site.get(gap.site)
        if candidate is not None:
            rows.append(_candidate_row(
                gap.site,
                gap.terminator,
                slot,
                candidate,
                "exact_site_candidate",
            ))
            continue
        candidate = by_slot.get((gap.site.object_index, slot))
        if candidate is not None:
            rows.append(_candidate_row(
                gap.site,
                gap.terminator,
                slot,
                candidate,
                "same_slot_candidate",
            ))
            continue
        disposition = absent_by_slot.get((gap.site.object_index, slot))
        if disposition is not None:
            assert disposition.target is not None
            rows.append(MissingRipResolverProvenanceDisposition(
                gap.site,
                gap.terminator,
                slot,
                "source_site_absent_candidate",
                disposition.family,
                disposition.relocation_sha256,
                None,
                disposition.resolver,
                disposition.target,
            ))
            continue
        rows.append(MissingRipResolverProvenanceDisposition(
            gap.site,
            gap.terminator,
            slot,
            "unmatched",
            None,
            None,
            None,
            None,
            None,
        ))
    exact = tuple(sorted(rows))
    expected_absent_rip_count = sum(
        gap.status == ABSENT
        and gap.family == "rip_relative_memory_operand"
        for gap in census.dispositions
    )
    if (
        len(exact) != expected_absent_rip_count
        or len({row.site for row in exact}) != len(exact)
    ):
        _fail("missing RIP resolver provenance is incomplete or duplicated")
    return closure_bytes, resolver_bytes, exact


@dataclass(frozen=True, slots=True, init=False)
class MissingRipResolverProvenanceInventory:
    """Factory-minted G6I10D root-resolver opportunity census."""

    source_closure_sha256: str
    resolver_inventory_sha256: str
    boundary_index_sha256: str
    dispositions: tuple[MissingRipResolverProvenanceDisposition, ...]
    absent_rip_site_count: int
    exact_site_candidate_count: int
    same_slot_candidate_count: int
    source_site_absent_candidate_count: int
    unmatched_count: int
    ifunc_candidate_count: int
    irelative_candidate_count: int
    root_observed_target_count: int
    exact_rip_frontier_scanned: bool
    root_resolver_provenance_bound: bool
    non_authoritative: bool
    resolver_causality_bound: bool
    slot_immutability_bound: bool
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
    inventory_sha256: str
    _closure: MissingOperandRegistryObservationClosure = field(
        repr=False, compare=False
    )
    _resolver_inventory: RuntimeResolverCandidateInventory = field(
        repr=False, compare=False
    )
    _source_bytes: tuple[bytes, bytes] = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        closure: MissingOperandRegistryObservationClosure,
        resolver_inventory: RuntimeResolverCandidateInventory,
        components: tuple[object, ...],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError(
                "MissingRipResolverProvenanceInventory is factory-minted"
            )
        closure_bytes, resolver_bytes, dispositions = components
        values: dict[str, object] = {
            "source_closure_sha256": hashlib.sha256(closure_bytes).hexdigest(),
            "resolver_inventory_sha256": hashlib.sha256(resolver_bytes).hexdigest(),
            "boundary_index_sha256": resolver_inventory.boundary_index_sha256,
            "dispositions": dispositions,
            "absent_rip_site_count": len(dispositions),
            "exact_site_candidate_count": sum(
                row.match_kind == "exact_site_candidate" for row in dispositions
            ),
            "same_slot_candidate_count": sum(
                row.match_kind == "same_slot_candidate" for row in dispositions
            ),
            "source_site_absent_candidate_count": sum(
                row.match_kind == "source_site_absent_candidate"
                for row in dispositions
            ),
            "unmatched_count": sum(
                row.match_kind == "unmatched" for row in dispositions
            ),
            "ifunc_candidate_count": sum(
                row.resolver_family == "ifunc_definition" for row in dispositions
            ),
            "irelative_candidate_count": sum(
                row.resolver_family == "irelative_addend" for row in dispositions
            ),
            "root_observed_target_count": sum(
                row.target is not None for row in dispositions
            ),
            "exact_rip_frontier_scanned": True,
            "root_resolver_provenance_bound": True,
            "non_authoritative": True,
            **{name: False for name in _FALSE_FLAGS},
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            "inventory_sha256": "",
            "_closure": closure,
            "_resolver_inventory": resolver_inventory,
            "_source_bytes": (closure_bytes, resolver_bytes),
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
            "boundary_index_sha256": self.boundary_index_sha256,
            "counts": {
                "absent_rip_sites": self.absent_rip_site_count,
                "exact_site_candidates": self.exact_site_candidate_count,
                "ifunc_candidates": self.ifunc_candidate_count,
                "irelative_candidates": self.irelative_candidate_count,
                "root_observed_targets": self.root_observed_target_count,
                "same_slot_candidates": self.same_slot_candidate_count,
                "source_site_absent_candidates": (
                    self.source_site_absent_candidate_count
                ),
                "unmatched": self.unmatched_count,
            },
            "dispositions": [row.canonical_payload() for row in self.dispositions],
            "flags": {
                "exact_rip_frontier_scanned": self.exact_rip_frontier_scanned,
                "non_authoritative": self.non_authoritative,
                "root_resolver_provenance_bound": (
                    self.root_resolver_provenance_bound
                ),
                **{name: getattr(self, name) for name in _FALSE_FLAGS},
            },
            "inventory_sha256": self.inventory_sha256,
            "resolver_inventory_sha256": self.resolver_inventory_sha256,
            "schema_version": self.schema_version,
            "source_closure_sha256": self.source_closure_sha256,
        }

    def _unsigned_bytes(self, deadline: float | None = None) -> bytes:
        payload = self._payload()
        payload["inventory_sha256"] = ""
        return _canonical(payload, deadline)

    def canonical_bytes(self, deadline_monotonic: float | None = None) -> bytes:
        deadline = _deadline(deadline_monotonic)
        current = _components(
            self._closure,
            self._resolver_inventory,
            deadline,
        )
        expected_counts = {
            kind: sum(row.match_kind == kind for row in self.dispositions)
            for kind in _MATCH_KINDS
        }
        if (
            type(self) is not MissingRipResolverProvenanceInventory
            or type(self._source_bytes) is not tuple
            or len(self._source_bytes) != 2
            or any(type(raw) is not bytes for raw in self._source_bytes)
            or type(self.dispositions) is not tuple
            or any(
                type(row) is not MissingRipResolverProvenanceDisposition
                for row in self.dispositions
            )
            or any(
                type(getattr(self, name)) is not str
                or len(getattr(self, name)) != 64
                or any(
                    character not in "0123456789abcdef"
                    for character in getattr(self, name)
                )
                for name in _DIGEST_FIELDS
            )
            or any(type(getattr(self, name)) is not int for name in _COUNT_FIELDS)
            or current[:2] != self._source_bytes
            or current[2] != self.dispositions
            or self.source_closure_sha256
            != hashlib.sha256(current[0]).hexdigest()
            or self.resolver_inventory_sha256
            != hashlib.sha256(current[1]).hexdigest()
            or self.boundary_index_sha256
            != self._resolver_inventory.boundary_index_sha256
            or self.absent_rip_site_count != len(self.dispositions)
            or self.exact_site_candidate_count
            != expected_counts["exact_site_candidate"]
            or self.same_slot_candidate_count
            != expected_counts["same_slot_candidate"]
            or self.source_site_absent_candidate_count
            != expected_counts["source_site_absent_candidate"]
            or self.unmatched_count != expected_counts["unmatched"]
            or self.ifunc_candidate_count
            != sum(
                row.resolver_family == "ifunc_definition"
                for row in self.dispositions
            )
            or self.irelative_candidate_count
            != sum(
                row.resolver_family == "irelative_addend"
                for row in self.dispositions
            )
            or self.root_observed_target_count
            != self.absent_rip_site_count - self.unmatched_count
            or self.exact_rip_frontier_scanned is not True
            or self.root_resolver_provenance_bound is not True
            or self.non_authoritative is not True
            or any(getattr(self, name) is not False for name in _FALSE_FLAGS)
            or type(self.schema_version) is not int
            or self.schema_version != SCHEMA_VERSION
            or type(self.backend) is not str
            or self.backend != BACKEND
            or self.inventory_sha256
            != hashlib.sha256(self._unsigned_bytes(deadline)).hexdigest()
        ):
            _fail("missing RIP resolver provenance is stale or forged")
        return _canonical(self._payload(), deadline)

    def digest(self, deadline_monotonic: float | None = None) -> str:
        return hashlib.sha256(self.canonical_bytes(deadline_monotonic)).hexdigest()

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError(
            "MissingRipResolverProvenanceInventory cannot be serialized"
        )


def bind_missing_rip_resolver_provenance(
    closure: MissingOperandRegistryObservationClosure,
    resolver_inventory: RuntimeResolverCandidateInventory,
    *,
    deadline_monotonic: float | None = None,
) -> MissingRipResolverProvenanceInventory:
    """Bind exact G6H root candidates to the G6I10C absent RIP frontier."""

    deadline = _deadline(deadline_monotonic)
    components = _components(closure, resolver_inventory, deadline)
    result = MissingRipResolverProvenanceInventory(
        _TOKEN,
        closure,
        resolver_inventory,
        components,
    )
    result.canonical_bytes(deadline)
    return result


__all__ = [
    "BACKEND",
    "SCHEMA_VERSION",
    "MissingRipResolverProvenanceDisposition",
    "MissingRipResolverProvenanceError",
    "MissingRipResolverProvenanceInventory",
    "bind_missing_rip_resolver_provenance",
]
