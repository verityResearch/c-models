"""Exact G6I10K RIP-frontier transition and slot provenance.

G6I10L joins one resolver-rule census to the exact prior G6I9C registry
observation closure retained in the same process.  It distinguishes retained
observed-history sites, retained registry-absent sites, and sites first reached
after the resolver-rule union.  The contract also groups exact RIP-relative
slots, but emits no rule and does not infer a per-site reachability predecessor.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
import json
import math
import threading
import time
from typing import NoReturn
import weakref

from .forward_edge_live_decoder import ObjectRelativeLocation
from .forward_edge_missing_operand_census import (
    MissingOperandCensus,
    MissingOperandDisposition,
)
from .forward_edge_missing_operand_observability import (
    ABSENT,
    OBSERVED,
    MissingOperandRegistryObservationClosure,
)
from .forward_edge_missing_rip_resolver_rule_reachability import (
    MissingRipResolverRuleReachabilityInventory,
)
from .forward_edge_observed_operand_provenance import (
    ObservedOperandProvenanceDisposition,
)
from .forward_edge_partitioned_reachability import (
    PartitionedReachabilityContract,
)
from .forward_edge_pre_root_indirect import ExactIndirectOperand


SCHEMA_VERSION = 1
BACKEND = "resolver-rip-frontier-provenance-x86_64-v1"
MAX_CANONICAL_BYTES = 2 * 1024 * 1024
EXPECTED_PRIOR_RIP_SITE_COUNT = 96
EXPECTED_CURRENT_RIP_SITE_COUNT = 66
EXPECTED_PROMOTED_RIP_SITE_COUNT = 34
EXPECTED_RETAINED_OBSERVED_COUNT = 16
EXPECTED_RETAINED_ABSENT_COUNT = 46
EXPECTED_NEWLY_REACHED_COUNT = 4

RETAINED_OBSERVED = "retained_observed_history"
RETAINED_ABSENT = "retained_registry_absent_unpromoted"
NEWLY_REACHED = "newly_reached_after_resolver_rule_union"
_KINDS = (RETAINED_OBSERVED, RETAINED_ABSENT, NEWLY_REACHED)

_TRUE_FLAGS = (
    "exact_current_frontier_bound",
    "exact_prior_frontier_bound",
    "exact_frontier_transition_bound",
    "registry_observation_closure_retained",
    "resolver_rule_union_retained",
    "observed_history_routes_retained",
    "slot_alias_groups_complete",
)
_FALSE_FLAGS = (
    "per_site_reachability_predecessor_bound",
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
_MINT_LOCK = threading.Lock()
_MINTS: dict[
    int,
    tuple[weakref.ReferenceType[object], object, tuple[object, ...], bytes],
] = {}


class ResolverRipFrontierProvenanceError(RuntimeError):
    """The G6I10K/G6I9C exact frontier join failed closed."""


def _fail(message: str) -> NoReturn:
    raise ResolverRipFrontierProvenanceError(message)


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
        _fail("resolver RIP frontier provenance deadline expired")
    return result


def _check(deadline: float | None) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        _fail("resolver RIP frontier provenance deadline expired")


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
            if ordinal % 256 == 0:
                _check(deadline)
            raw = chunk.encode("ascii")
            if len(raw) > MAX_CANONICAL_BYTES - len(result):
                _fail("resolver RIP frontier provenance exceeds byte capacity")
            result.extend(raw)
    except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
        raise ResolverRipFrontierProvenanceError(
            "resolver RIP frontier provenance is not canonical JSON"
        ) from exc
    _check(deadline)
    return bytes(result)


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _release(key: int, reference: weakref.ReferenceType[object]) -> None:
    with _MINT_LOCK:
        current = _MINTS.get(key)
        if current is not None and current[0] is reference:
            _MINTS.pop(key, None)


def _retain(owner: object, sources: tuple[object, ...], state: bytes) -> object:
    witness = object()
    key = id(owner)
    reference = weakref.ref(
        owner,
        lambda observed, retained_key=key: _release(retained_key, observed),
    )
    with _MINT_LOCK:
        if key in _MINTS:
            _fail("resolver RIP frontier provenance mint identity collided")
        _MINTS[key] = (reference, witness, sources, state)
    return witness


def _current(
    owner: object,
    witness: object,
    sources: tuple[object, ...],
    state: bytes,
) -> bool:
    with _MINT_LOCK:
        retained = _MINTS.get(id(owner))
    return bool(
        retained is not None
        and retained[0]() is owner
        and retained[1] is witness
        and len(retained[2]) == len(sources)
        and all(
            left is right
            for left, right in zip(retained[2], sources, strict=True)
        )
        and hmac.compare_digest(retained[3], state)
    )


def _is_rip(row: MissingOperandDisposition) -> bool:
    return bool(
        row.family == "rip_relative_memory_operand"
        and row.operand.operand_kind == "memory"
        and row.operand.rip_relative is True
    )


def _slot(row: MissingOperandDisposition) -> int:
    result = (
        row.site.virtual_address
        + row.operand.instruction_size
        + row.operand.displacement
    )
    if not 0 <= result < 1 << 64:
        _fail("RIP-relative slot address is outside uint64")
    return result


@dataclass(frozen=True, order=True, slots=True)
class ResolverRipFrontierDisposition:
    site: ObjectRelativeLocation
    terminator: str
    operand: ExactIndirectOperand
    slot_virtual_address: int
    provenance_kind: str
    observed_targets: tuple[ObjectRelativeLocation, ...]
    observed_path_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        observed = self.provenance_kind == RETAINED_OBSERVED
        if (
            type(self.site) is not ObjectRelativeLocation
            or self.terminator not in {"call_indirect", "jump_indirect"}
            or type(self.operand) is not ExactIndirectOperand
            or self.operand.terminator != self.terminator
            or self.operand.operand_kind != "memory"
            or self.operand.rip_relative is not True
            or type(self.slot_virtual_address) is not int
            or self.slot_virtual_address
            != self.site.virtual_address
            + self.operand.instruction_size
            + self.operand.displacement
            or not 0 <= self.slot_virtual_address < 1 << 64
            or self.provenance_kind not in _KINDS
            or type(self.observed_targets) is not tuple
            or self.observed_targets
            != tuple(sorted(set(self.observed_targets)))
            or any(
                type(target) is not ObjectRelativeLocation
                for target in self.observed_targets
            )
            or type(self.observed_path_ids) is not tuple
            or self.observed_path_ids
            != tuple(sorted(set(self.observed_path_ids)))
            or any(
                type(path_id) is not int or path_id < 0
                for path_id in self.observed_path_ids
            )
            or observed != bool(self.observed_targets)
            or observed != bool(self.observed_path_ids)
        ):
            raise ValueError("resolver RIP frontier disposition is malformed")

    def canonical_payload(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "observed_path_ids": list(self.observed_path_ids),
            "observed_targets": [
                target.canonical_payload() for target in self.observed_targets
            ],
            "operand": self.operand.canonical_payload(),
            "provenance_kind": self.provenance_kind,
            "site": self.site.canonical_payload(),
            "slot_virtual_address": self.slot_virtual_address,
            "terminator": self.terminator,
        }


@dataclass(frozen=True, order=True, slots=True)
class PromotedResolverRipDisposition:
    site: ObjectRelativeLocation
    terminator: str
    rule_sha256: str

    def __post_init__(self) -> None:
        if (
            type(self.site) is not ObjectRelativeLocation
            or self.terminator not in {"call_indirect", "jump_indirect"}
            or type(self.rule_sha256) is not str
            or len(self.rule_sha256) != 64
            or any(character not in "0123456789abcdef" for character in self.rule_sha256)
        ):
            raise ValueError("promoted resolver RIP disposition is malformed")

    def canonical_payload(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "rule_sha256": self.rule_sha256,
            "site": self.site.canonical_payload(),
            "terminator": self.terminator,
        }


@dataclass(frozen=True, order=True, slots=True)
class ResolverRipSlotGroup:
    object_index: int
    slot_virtual_address: int
    sites: tuple[ObjectRelativeLocation, ...]
    provenance_kinds: tuple[str, ...]
    site_count: int
    mixed_provenance: bool

    def __post_init__(self) -> None:
        if (
            type(self.object_index) is not int
            or self.object_index < 0
            or type(self.slot_virtual_address) is not int
            or not 0 <= self.slot_virtual_address < 1 << 64
            or type(self.sites) is not tuple
            or not self.sites
            or self.sites != tuple(sorted(set(self.sites)))
            or any(
                type(site) is not ObjectRelativeLocation
                or site.object_index != self.object_index
                for site in self.sites
            )
            or type(self.provenance_kinds) is not tuple
            or not self.provenance_kinds
            or self.provenance_kinds
            != tuple(sorted(set(self.provenance_kinds)))
            or any(kind not in _KINDS for kind in self.provenance_kinds)
            or self.site_count != len(self.sites)
            or self.mixed_provenance is not (len(self.provenance_kinds) > 1)
        ):
            raise ValueError("resolver RIP slot group is malformed")

    def canonical_payload(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "mixed_provenance": self.mixed_provenance,
            "object_index": self.object_index,
            "provenance_kinds": list(self.provenance_kinds),
            "site_count": self.site_count,
            "sites": [site.canonical_payload() for site in self.sites],
            "slot_virtual_address": self.slot_virtual_address,
        }


def _components(
    current: MissingOperandCensus,
    closure: MissingOperandRegistryObservationClosure,
    deadline: float | None,
) -> tuple[object, ...]:
    if type(current) is not MissingOperandCensus:
        raise TypeError("current must be one exact G6I10K census")
    if type(closure) is not MissingOperandRegistryObservationClosure:
        raise TypeError("closure must be one exact G6I10C closure")
    current_bytes = current.canonical_bytes(deadline)
    inventory_bytes, observability_bytes, closure_bytes = (
        closure.canonical_chain_bytes(deadline)
    )
    current_partition = current._source
    observability = closure._source
    observed_inventory = observability._source
    prior = observed_inventory._census
    prior_bytes = observed_inventory._source_states[0]
    resolver = getattr(current_partition, "_inventory", None)
    prior_partition = getattr(prior, "_source", None)
    if (
        type(current_partition) is not PartitionedReachabilityContract
        or type(resolver) is not MissingRipResolverRuleReachabilityInventory
        or type(prior) is not MissingOperandCensus
        or type(prior_partition) is not PartitionedReachabilityContract
        or getattr(prior_partition, "_inventory", None) is not resolver._previous
        or current.resolver_causality_bound is not True
        or current.every_resolver_rule_retained is not True
        or current.target_inference_performed is not False
        or closure.current_registry_gap_observation_complete is not True
        or closure.registry_absence_bound is not True
        or closure.non_authoritative is not True
    ):
        _fail("resolver RIP frontier source lineage differs")

    current_rip = {row.site: row for row in current.dispositions if _is_rip(row)}
    prior_rip = {row.site: row for row in prior.dispositions if _is_rip(row)}
    observed_rows: dict[
        ObjectRelativeLocation, ObservedOperandProvenanceDisposition
    ] = {
        row.site: row
        for row in observed_inventory.dispositions
        if row.family == "rip_relative_memory_operand"
    }
    statuses = {
        row.site: row.status
        for row in observability.dispositions
        if row.family == "rip_relative_memory_operand"
    }
    promoted = tuple(sorted(
        PromotedResolverRipDisposition(
            rule.site,
            rule.terminator,
            rule.digest(),
        )
        for rule in resolver._binding.indirect_site_rules
    ))
    promoted_sites = {row.site for row in promoted}
    if (
        len(current_rip) != EXPECTED_CURRENT_RIP_SITE_COUNT
        or len(prior_rip) != EXPECTED_PRIOR_RIP_SITE_COUNT
        or len(promoted) != EXPECTED_PROMOTED_RIP_SITE_COUNT
        or len(statuses) != len(prior_rip)
        or set(statuses) != set(prior_rip)
        or set(prior_rip) - set(current_rip) != promoted_sites
        or promoted_sites & set(current_rip)
        or any(
            prior_rip[row.site].terminator != row.terminator
            for row in promoted
        )
        or any(status not in {OBSERVED, ABSENT} for status in statuses.values())
    ):
        _fail("resolver RIP frontier transition is incomplete")

    rows: list[ResolverRipFrontierDisposition] = []
    for ordinal, (site, row) in enumerate(sorted(current_rip.items())):
        if ordinal % 32 == 0:
            _check(deadline)
        observed = observed_rows.get(site)
        if site not in prior_rip:
            kind = NEWLY_REACHED
        elif statuses[site] == OBSERVED:
            kind = RETAINED_OBSERVED
        else:
            kind = RETAINED_ABSENT
        if (
            (
                site in prior_rip
                and (
                    prior_rip[site].terminator != row.terminator
                    or prior_rip[site].operand != row.operand
                )
            )
            or (kind == RETAINED_OBSERVED) != (observed is not None)
            or (
                observed is not None
                and (
                    observed.terminator != row.terminator
                    or observed.operand != row.operand
                )
            )
        ):
            _fail("resolver RIP observed-history provenance differs")
        rows.append(ResolverRipFrontierDisposition(
            site,
            row.terminator,
            row.operand,
            _slot(row),
            kind,
            observed.observed_targets if observed is not None else (),
            observed.observed_path_ids if observed is not None else (),
        ))
    dispositions = tuple(rows)
    counts = {
        kind: sum(row.provenance_kind == kind for row in dispositions)
        for kind in _KINDS
    }
    if (
        counts[RETAINED_OBSERVED] != EXPECTED_RETAINED_OBSERVED_COUNT
        or counts[RETAINED_ABSENT] != EXPECTED_RETAINED_ABSENT_COUNT
        or counts[NEWLY_REACHED] != EXPECTED_NEWLY_REACHED_COUNT
    ):
        _fail("resolver RIP frontier provenance counts differ")

    grouped: dict[tuple[int, int], list[ResolverRipFrontierDisposition]] = {}
    for row in dispositions:
        grouped.setdefault(
            (row.site.object_index, row.slot_virtual_address), []
        ).append(row)
    slot_groups = tuple(
        ResolverRipSlotGroup(
            object_index,
            slot_address,
            tuple(sorted(row.site for row in members)),
            tuple(sorted({row.provenance_kind for row in members})),
            len(members),
            len({row.provenance_kind for row in members}) > 1,
        )
        for (object_index, slot_address), members in sorted(grouped.items())
    )
    return (
        current_bytes,
        inventory_bytes,
        observability_bytes,
        closure_bytes,
        prior_bytes,
        prior,
        resolver,
        dispositions,
        promoted,
        slot_groups,
    )


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class ResolverRipFrontierProvenanceInventory:
    current_census_sha256: str
    current_census_content_sha256: str
    prior_census_sha256: str
    prior_census_content_sha256: str
    registry_closure_sha256: str
    resolver_reachability_sha256: str
    resolver_rule_binding_sha256: str
    dispositions: tuple[ResolverRipFrontierDisposition, ...]
    promoted: tuple[PromotedResolverRipDisposition, ...]
    slot_groups: tuple[ResolverRipSlotGroup, ...]
    current_rip_site_count: int
    prior_rip_site_count: int
    promoted_rip_site_count: int
    retained_observed_history_count: int
    retained_registry_absent_count: int
    newly_reached_count: int
    unique_slot_count: int
    shared_slot_count: int
    mixed_provenance_slot_count: int
    schema_version: int
    backend: str
    inventory_sha256: str
    exact_current_frontier_bound: bool
    exact_prior_frontier_bound: bool
    exact_frontier_transition_bound: bool
    registry_observation_closure_retained: bool
    resolver_rule_union_retained: bool
    observed_history_routes_retained: bool
    slot_alias_groups_complete: bool
    per_site_reachability_predecessor_bound: bool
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
    non_authoritative: bool
    _current_census: MissingOperandCensus = field(repr=False, compare=False)
    _closure: MissingOperandRegistryObservationClosure = field(
        repr=False, compare=False
    )
    _source_bytes: tuple[bytes, bytes, bytes, bytes, bytes] = field(
        repr=False, compare=False
    )
    _state: bytes = field(repr=False, compare=False)
    _witness: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        current: MissingOperandCensus,
        closure: MissingOperandRegistryObservationClosure,
        components: tuple[object, ...],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError(
                "ResolverRipFrontierProvenanceInventory is builder-minted"
            )
        (
            current_bytes,
            inventory_bytes,
            observability_bytes,
            closure_bytes,
            prior_bytes,
            prior,
            resolver,
            dispositions,
            promoted,
            slot_groups,
        ) = components
        values: dict[str, object] = {
            "current_census_sha256": _sha(current_bytes),
            "current_census_content_sha256": current.census_sha256,
            "prior_census_sha256": _sha(prior_bytes),
            "prior_census_content_sha256": prior.census_sha256,
            "registry_closure_sha256": _sha(closure_bytes),
            "resolver_reachability_sha256": resolver.inventory_sha256,
            "resolver_rule_binding_sha256": resolver.resolver_rule_binding_sha256,
            "dispositions": dispositions,
            "promoted": promoted,
            "slot_groups": slot_groups,
            "current_rip_site_count": len(dispositions),
            "prior_rip_site_count": (
                len(dispositions) + len(promoted) - sum(
                    row.provenance_kind == NEWLY_REACHED
                    for row in dispositions
                )
            ),
            "promoted_rip_site_count": len(promoted),
            "retained_observed_history_count": sum(
                row.provenance_kind == RETAINED_OBSERVED
                for row in dispositions
            ),
            "retained_registry_absent_count": sum(
                row.provenance_kind == RETAINED_ABSENT for row in dispositions
            ),
            "newly_reached_count": sum(
                row.provenance_kind == NEWLY_REACHED for row in dispositions
            ),
            "unique_slot_count": len(slot_groups),
            "shared_slot_count": sum(row.site_count > 1 for row in slot_groups),
            "mixed_provenance_slot_count": sum(
                row.mixed_provenance for row in slot_groups
            ),
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            "inventory_sha256": "",
            **{name: True for name in _TRUE_FLAGS},
            **{name: False for name in _FALSE_FLAGS},
            "non_authoritative": True,
            "_current_census": current,
            "_closure": closure,
            "_source_bytes": (
                current_bytes,
                inventory_bytes,
                observability_bytes,
                closure_bytes,
                prior_bytes,
            ),
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, "inventory_sha256", _sha(self._unsigned_bytes()))
        state = self._state_bytes()
        object.__setattr__(self, "_state", state)
        object.__setattr__(self, "_witness", _retain(
            self,
            self._sources(),
            state,
        ))

    def _payload(self) -> dict[str, object]:
        return {
            "backend": self.backend,
            "counts": {
                "current_rip_sites": self.current_rip_site_count,
                "mixed_provenance_slots": self.mixed_provenance_slot_count,
                "newly_reached": self.newly_reached_count,
                "prior_rip_sites": self.prior_rip_site_count,
                "promoted_rip_sites": self.promoted_rip_site_count,
                "retained_observed_history": (
                    self.retained_observed_history_count
                ),
                "retained_registry_absent": (
                    self.retained_registry_absent_count
                ),
                "shared_slots": self.shared_slot_count,
                "unique_slots": self.unique_slot_count,
            },
            "current_census_content_sha256": (
                self.current_census_content_sha256
            ),
            "current_census_sha256": self.current_census_sha256,
            "dispositions": [row.canonical_payload() for row in self.dispositions],
            "flags": {
                **{name: getattr(self, name) for name in _TRUE_FLAGS},
                **{name: getattr(self, name) for name in _FALSE_FLAGS},
                "non_authoritative": self.non_authoritative,
            },
            "inventory_sha256": self.inventory_sha256,
            "prior_census_content_sha256": self.prior_census_content_sha256,
            "prior_census_sha256": self.prior_census_sha256,
            "promoted": [row.canonical_payload() for row in self.promoted],
            "registry_closure_sha256": self.registry_closure_sha256,
            "resolver_reachability_sha256": self.resolver_reachability_sha256,
            "resolver_rule_binding_sha256": self.resolver_rule_binding_sha256,
            "schema_version": self.schema_version,
            "slot_groups": [row.canonical_payload() for row in self.slot_groups],
        }

    def _unsigned_bytes(self, deadline: float | None = None) -> bytes:
        payload = self._payload()
        payload["inventory_sha256"] = ""
        return _canonical(payload, deadline)

    def _state_bytes(self, deadline: float | None = None) -> bytes:
        return _canonical(self._payload(), deadline)

    def _sources(self) -> tuple[object, ...]:
        return (
            self._current_census,
            self._closure,
            self._source_bytes,
            self.dispositions,
            self.promoted,
            self.slot_groups,
            self.inventory_sha256,
            self._state,
        )

    def _fast_validate(self) -> bool:
        """Validate the just-minted local carrier without rewalking sources."""

        try:
            prior = self._closure._source._source._census
            resolver = self._current_census._source._inventory
            state = self._state_bytes()
            counts = {
                kind: sum(
                    row.provenance_kind == kind for row in self.dispositions
                )
                for kind in _KINDS
            }
        except (AttributeError, TypeError, ValueError):
            return False
        return bool(
            type(self) is ResolverRipFrontierProvenanceInventory
            and type(resolver) is MissingRipResolverRuleReachabilityInventory
            and type(prior) is MissingOperandCensus
            and _current(self, self._witness, self._sources(), state)
            and hmac.compare_digest(state, self._state)
            and self.current_census_sha256 == _sha(self._source_bytes[0])
            and self.current_census_content_sha256
            == self._current_census.census_sha256
            and self.prior_census_sha256 == _sha(self._source_bytes[4])
            and self.prior_census_content_sha256 == prior.census_sha256
            and self.registry_closure_sha256 == _sha(self._source_bytes[3])
            and self.resolver_reachability_sha256 == resolver.inventory_sha256
            and self.resolver_rule_binding_sha256
            == resolver.resolver_rule_binding_sha256
            and self.current_rip_site_count == EXPECTED_CURRENT_RIP_SITE_COUNT
            and self.prior_rip_site_count == EXPECTED_PRIOR_RIP_SITE_COUNT
            and self.promoted_rip_site_count
            == EXPECTED_PROMOTED_RIP_SITE_COUNT
            and self.promoted_rip_site_count == len(self.promoted)
            and self.retained_observed_history_count
            == counts[RETAINED_OBSERVED]
            and self.retained_registry_absent_count == counts[RETAINED_ABSENT]
            and self.newly_reached_count == counts[NEWLY_REACHED]
            and self.unique_slot_count == len(self.slot_groups)
            and self.shared_slot_count
            == sum(row.site_count > 1 for row in self.slot_groups)
            and self.mixed_provenance_slot_count
            == sum(row.mixed_provenance for row in self.slot_groups)
            and all(getattr(self, name) is True for name in _TRUE_FLAGS)
            and all(getattr(self, name) is False for name in _FALSE_FLAGS)
            and self.non_authoritative is True
            and self.schema_version == SCHEMA_VERSION
            and self.backend == BACKEND
            and self.inventory_sha256 == _sha(self._unsigned_bytes())
        )

    def canonical_bytes(self, deadline_monotonic: float | None = None) -> bytes:
        deadline = _deadline(deadline_monotonic)
        current = _components(self._current_census, self._closure, deadline)
        state = self._state_bytes(deadline)
        counts = {
            kind: sum(row.provenance_kind == kind for row in self.dispositions)
            for kind in _KINDS
        }
        if (
            type(self) is not ResolverRipFrontierProvenanceInventory
            or not _current(self, self._witness, self._sources(), state)
            or not hmac.compare_digest(state, self._state)
            or current[:5] != self._source_bytes
            or current[7] != self.dispositions
            or current[8] != self.promoted
            or current[9] != self.slot_groups
            or self.current_census_sha256 != _sha(current[0])
            or self.current_census_content_sha256
            != self._current_census.census_sha256
            or self.prior_census_sha256 != _sha(current[4])
            or self.prior_census_content_sha256 != current[5].census_sha256
            or self.registry_closure_sha256 != _sha(current[3])
            or self.resolver_reachability_sha256 != current[6].inventory_sha256
            or self.resolver_rule_binding_sha256
            != current[6].resolver_rule_binding_sha256
            or self.current_rip_site_count != len(self.dispositions)
            or self.prior_rip_site_count != EXPECTED_PRIOR_RIP_SITE_COUNT
            or self.promoted_rip_site_count != len(self.promoted)
            or self.retained_observed_history_count
            != counts[RETAINED_OBSERVED]
            or self.retained_registry_absent_count != counts[RETAINED_ABSENT]
            or self.newly_reached_count != counts[NEWLY_REACHED]
            or self.unique_slot_count != len(self.slot_groups)
            or self.shared_slot_count
            != sum(row.site_count > 1 for row in self.slot_groups)
            or self.mixed_provenance_slot_count
            != sum(row.mixed_provenance for row in self.slot_groups)
            or any(getattr(self, name) is not True for name in _TRUE_FLAGS)
            or any(getattr(self, name) is not False for name in _FALSE_FLAGS)
            or self.non_authoritative is not True
            or self.schema_version != SCHEMA_VERSION
            or self.backend != BACKEND
            or self.inventory_sha256 != _sha(self._unsigned_bytes(deadline))
        ):
            _fail("resolver RIP frontier provenance is stale or forged")
        return state

    def digest(self, deadline_monotonic: float | None = None) -> str:
        return _sha(self.canonical_bytes(deadline_monotonic))

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError(
            "ResolverRipFrontierProvenanceInventory cannot be serialized"
        )


def bind_resolver_rip_frontier_provenance(
    current: MissingOperandCensus,
    closure: MissingOperandRegistryObservationClosure,
    *,
    deadline_monotonic: float | None = None,
) -> ResolverRipFrontierProvenanceInventory:
    """Bind the exact G6I10K RIP frontier to prior observed/absent history."""

    deadline = _deadline(deadline_monotonic)
    components = _components(current, closure, deadline)
    result = ResolverRipFrontierProvenanceInventory(
        _TOKEN,
        current,
        closure,
        components,
    )
    if not result._fast_validate():
        _fail("resolver RIP frontier provenance failed local mint validation")
    return result


__all__ = [
    "BACKEND",
    "NEWLY_REACHED",
    "RETAINED_ABSENT",
    "RETAINED_OBSERVED",
    "ResolverRipFrontierDisposition",
    "ResolverRipFrontierProvenanceError",
    "ResolverRipFrontierProvenanceInventory",
    "ResolverRipSlotGroup",
    "SCHEMA_VERSION",
    "bind_resolver_rip_frontier_provenance",
]
