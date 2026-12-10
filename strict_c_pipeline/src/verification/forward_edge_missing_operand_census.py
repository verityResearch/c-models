"""Exact operand-family census for the partitioned G6I7 gap frontier.

G6I8 classifies only reached ``missing_family`` sites from one exact G6I7
contract.  It resolves each site by binary search in its retained packed
boundary snapshot and preserves the full decoded operand.  The census emits
no target rule and grants no graph, history, confinement, or verifier authority.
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
from .forward_edge_partitioned_reachability import PartitionedReachabilityContract
from .forward_edge_missing_rip_resolver_rule_reachability import (
    MissingRipResolverRuleReachabilityInventory,
)
from .forward_edge_pre_root_indirect import (
    ExactIndirectOperand,
    decode_exact_indirect_operand,
)
from .forward_edge_streaming_index import (
    PackedBoundaryRow,
    PackedBoundarySnapshot,
    _ROW,
    _unpack_row,
)


SCHEMA_VERSION = 1
BACKEND = "partitioned-missing-indirect-operand-census-x86_64-v1"
ORDINARY_PLT_SCHEMA_VERSION = 2
ORDINARY_PLT_BACKEND = (
    "partitioned-post-root-missing-indirect-operand-census-x86_64-v2"
)
RESOLVER_RULE_SCHEMA_VERSION = 3
RESOLVER_RULE_BACKEND = (
    "partitioned-resolver-rule-missing-indirect-operand-census-x86_64-v3"
)
MAX_CANONICAL_BYTES = 2 * 1024 * 1024
_FAMILIES = (
    "register_operand",
    "base_index_memory_operand",
    "rip_relative_memory_operand",
)
_FALSE_FLAGS = (
    "independent_rules_emitted",
    "boundary_reachability_complete",
    "independent_indirect_rules_complete",
    "exact_span_parity_bound",
    "complete_decoder_graph",
    "execution_history_bound",
    "gap_free_history",
    "runtime_history_bound",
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


class MissingOperandCensusError(RuntimeError):
    """G6I8 source provenance or exact operand classification failed closed."""


def _fail(message: str) -> NoReturn:
    raise MissingOperandCensusError(message)


def _resolver_source(source: PartitionedReachabilityContract) -> bool:
    return bool(
        type(source) is PartitionedReachabilityContract
        and type(source._inventory)
        is MissingRipResolverRuleReachabilityInventory
    )


def _schema_backend(
    source: PartitionedReachabilityContract,
) -> tuple[int, str]:
    if _resolver_source(source):
        return RESOLVER_RULE_SCHEMA_VERSION, RESOLVER_RULE_BACKEND
    if getattr(source, "post_root_slot_immutability_bound", False):
        return ORDINARY_PLT_SCHEMA_VERSION, ORDINARY_PLT_BACKEND
    return SCHEMA_VERSION, BACKEND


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
        _fail("missing operand census deadline expired")
    return result


def _check(deadline: float | None) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        _fail("missing operand census deadline expired")


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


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
                _fail("missing operand census exceeds canonical byte capacity")
            result.extend(raw)
    except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
        raise MissingOperandCensusError(
            "missing operand census is not canonical JSON"
        ) from exc
    _check(deadline)
    return bytes(result)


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
            _fail("missing operand census mint identity collided")
        _MINTS[key] = (reference, witness, sources, state)
    return witness


def _current(
    owner: object,
    witness: object,
    sources: tuple[object, ...],
    state: bytes,
) -> bool:
    with _MINT_LOCK:
        current = _MINTS.get(id(owner))
    return bool(
        current is not None
        and current[0]() is owner
        and current[1] is witness
        and len(current[2]) == len(sources)
        and all(left is right for left, right in zip(current[2], sources, strict=True))
        and hmac.compare_digest(current[3], state)
    )


def _family(operand: ExactIndirectOperand) -> str:
    if operand.operand_kind == "register":
        return "register_operand"
    if operand.rip_relative:
        return "rip_relative_memory_operand"
    return "base_index_memory_operand"


def _row_address(snapshot: PackedBoundarySnapshot, ordinal: int) -> int:
    return _ROW.unpack_from(snapshot.packed_rows, ordinal * _ROW.size)[0]


def _find_row(
    snapshot: PackedBoundarySnapshot,
    address: int,
) -> PackedBoundaryRow:
    low = 0
    high = snapshot.row_count
    while low < high:
        middle = (low + high) // 2
        candidate = _row_address(snapshot, middle)
        if candidate < address:
            low = middle + 1
        else:
            high = middle
    if low >= snapshot.row_count:
        _fail("missing indirect site is absent from its packed snapshot")
    row = _unpack_row(snapshot.packed_rows, low)
    if row.virtual_address != address:
        _fail("missing indirect site is absent from its packed snapshot")
    return row


@dataclass(frozen=True, order=True, slots=True)
class MissingOperandDisposition:
    site: ObjectRelativeLocation
    terminator: str
    family: str
    operand: ExactIndirectOperand

    def __post_init__(self) -> None:
        if (
            type(self.site) is not ObjectRelativeLocation
            or self.terminator not in {"call_indirect", "jump_indirect"}
            or self.family not in _FAMILIES
            or type(self.operand) is not ExactIndirectOperand
            or self.operand.terminator != self.terminator
            or _family(self.operand) != self.family
        ):
            raise ValueError("missing operand disposition is malformed")

    def canonical_payload(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "family": self.family,
            "operand": self.operand.canonical_payload(),
            "site": self.site.canonical_payload(),
            "terminator": self.terminator,
        }


def _components(
    source: PartitionedReachabilityContract,
    deadline: float | None,
) -> tuple[
    bytes,
    tuple[MissingOperandDisposition, ...],
    tuple[tuple[int, int, int, int], ...],
]:
    if type(source) is not PartitionedReachabilityContract:
        raise TypeError("source must be one exact G6I7 contract")
    source_bytes = source.canonical_bytes(deadline)
    inventory = source._inventory
    snapshots = source._snapshots
    missing = tuple(
        row
        for row in inventory.dispositions
        if row.status == "missing_family"
    )
    if (
        source.object_partition_complete is not True
        or source.production_partition_capacity_satisfied is not True
        or source.non_authoritative is not True
        or source.complete_decoder_graph is not False
        or len(missing) != inventory.missing_independent_rule_count
        or len(missing)
        != sum(row.missing_independent_rule_count for row in source.partitions)
        or len(snapshots) != source.partition_count
    ):
        _fail("G6I7 source does not expose one exact missing-site frontier")
    rows: list[MissingOperandDisposition] = []
    counts = [[item.object_index, 0, 0, 0] for item in snapshots]
    family_index = {name: ordinal + 1 for ordinal, name in enumerate(_FAMILIES)}
    for ordinal, disposition in enumerate(missing):
        if ordinal % 64 == 0:
            _check(deadline)
        site = disposition.site
        if not 0 <= site.object_index < len(snapshots):
            _fail("missing indirect site leaves the retained closure")
        boundary = _find_row(snapshots[site.object_index], site.virtual_address)
        try:
            operand = decode_exact_indirect_operand(boundary.raw_bytes)
        except (TypeError, ValueError, RuntimeError) as exc:
            raise MissingOperandCensusError(
                "missing site differs from exact operand decoder"
            ) from exc
        if (
            boundary.terminator != disposition.terminator
            or operand.terminator != disposition.terminator
        ):
            _fail("missing site terminator differs across G6I7 and held bytes")
        family = _family(operand)
        rows.append(
            MissingOperandDisposition(
                site,
                disposition.terminator,
                family,
                operand,
            )
        )
        counts[site.object_index][family_index[family]] += 1
    canonical_rows = tuple(sorted(rows))
    canonical_counts = tuple(tuple(item) for item in counts)
    if (
        len(canonical_rows) != len(missing)
        or len({row.site for row in canonical_rows}) != len(canonical_rows)
        or sum(sum(row[1:]) for row in canonical_counts) != len(canonical_rows)
    ):
        _fail("missing operand census is duplicate or incomplete")
    return source_bytes, canonical_rows, canonical_counts


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class MissingOperandCensus:
    source_contract_sha256: str
    source_inventory_sha256: str
    boundary_index_sha256: str
    dispositions: tuple[MissingOperandDisposition, ...]
    object_family_counts: tuple[tuple[int, int, int, int], ...]
    missing_site_count: int
    register_operand_count: int
    base_index_memory_operand_count: int
    rip_relative_memory_operand_count: int
    exact_gap_census_complete: bool
    logarithmic_row_lookup: bool
    independent_rules_emitted: bool
    boundary_reachability_complete: bool
    independent_indirect_rules_complete: bool
    post_root_slot_immutability_bound: bool
    resolver_causality_bound: bool
    every_resolver_rule_retained: bool
    target_inference_performed: bool
    exact_span_parity_bound: bool
    complete_decoder_graph: bool
    execution_history_bound: bool
    gap_free_history: bool
    runtime_history_bound: bool
    confinement_complete: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    non_authoritative: bool
    schema_version: int
    backend: str
    census_sha256: str
    _source: PartitionedReachabilityContract = field(repr=False, compare=False)
    _source_bytes: bytes = field(repr=False, compare=False)
    _state: bytes = field(repr=False, compare=False)
    _witness: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        source: PartitionedReachabilityContract,
        components: tuple[object, ...],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("MissingOperandCensus is builder-minted")
        source_bytes, dispositions, object_counts = components
        post_root_immutable = getattr(
            source,
            "post_root_slot_immutability_bound",
            False,
        )
        resolver_rules = _resolver_source(source)
        schema_version, backend = _schema_backend(source)
        values: dict[str, object] = {
            "source_contract_sha256": source.contract_sha256,
            "source_inventory_sha256": source.source_inventory_sha256,
            "boundary_index_sha256": source.boundary_index_sha256,
            "dispositions": dispositions,
            "object_family_counts": object_counts,
            "missing_site_count": len(dispositions),
            "register_operand_count": sum(row[1] for row in object_counts),
            "base_index_memory_operand_count": sum(
                row[2] for row in object_counts
            ),
            "rip_relative_memory_operand_count": sum(
                row[3] for row in object_counts
            ),
            "exact_gap_census_complete": True,
            "logarithmic_row_lookup": True,
            **{name: False for name in _FALSE_FLAGS},
            "post_root_slot_immutability_bound": post_root_immutable,
            "resolver_causality_bound": resolver_rules,
            "every_resolver_rule_retained": resolver_rules,
            "target_inference_performed": False,
            "non_authoritative": True,
            "schema_version": schema_version,
            "backend": backend,
            "census_sha256": "",
            "_source": source,
            "_source_bytes": source_bytes,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, "census_sha256", _sha(self._unsigned_bytes()))
        state = self._state_bytes()
        object.__setattr__(self, "_state", state)
        object.__setattr__(self, "_witness", _retain(self, self._sources(), state))

    def _sources(self) -> tuple[object, ...]:
        return (
            self._source,
            self._source_bytes,
            self.dispositions,
            self.object_family_counts,
            self.census_sha256,
            self._state,
        )

    def _payload(self) -> dict[str, object]:
        flags = {
            "exact_gap_census_complete": self.exact_gap_census_complete,
            "logarithmic_row_lookup": self.logarithmic_row_lookup,
            "non_authoritative": self.non_authoritative,
            "post_root_slot_immutability_bound": (
                self.post_root_slot_immutability_bound
            ),
            **{name: getattr(self, name) for name in _FALSE_FLAGS},
        }
        if self.resolver_causality_bound:
            flags["resolver_causality_bound"] = True
            flags["every_resolver_rule_retained"] = (
                self.every_resolver_rule_retained
            )
            flags["target_inference_performed"] = (
                self.target_inference_performed
            )
        return {
            "backend": self.backend,
            "boundary_index_sha256": self.boundary_index_sha256,
            "census_sha256": self.census_sha256,
            "counts": {
                "base_index_memory_operand": self.base_index_memory_operand_count,
                "missing_sites": self.missing_site_count,
                "register_operand": self.register_operand_count,
                "rip_relative_memory_operand": self.rip_relative_memory_operand_count,
            },
            "dispositions": [row.canonical_payload() for row in self.dispositions],
            "flags": flags,
            "object_family_counts": [list(row) for row in self.object_family_counts],
            "schema_version": self.schema_version,
            "source_contract_sha256": self.source_contract_sha256,
            "source_inventory_sha256": self.source_inventory_sha256,
        }

    def _unsigned_payload(self) -> dict[str, object]:
        payload = self._payload()
        payload["census_sha256"] = ""
        return payload

    def _unsigned_bytes(self, deadline: float | None = None) -> bytes:
        return _canonical_bytes(self._unsigned_payload(), deadline)

    def _state_bytes(self, deadline: float | None = None) -> bytes:
        return _canonical_bytes(self._payload(), deadline)

    def canonical_bytes(self, deadline_monotonic: float | None = None) -> bytes:
        deadline = _deadline(deadline_monotonic)
        current = _components(self._source, deadline)
        resolver_rules = _resolver_source(self._source)
        schema_version, backend = _schema_backend(self._source)
        state = self._state_bytes(deadline)
        if (
            type(self) is not MissingOperandCensus
            or not _current(self, self._witness, self._sources(), state)
            or not hmac.compare_digest(self._state, state)
            or current[0] != self._source_bytes
            or current[1] != self.dispositions
            or current[2] != self.object_family_counts
            or self.source_contract_sha256 != self._source.contract_sha256
            or self.source_inventory_sha256 != self._source.source_inventory_sha256
            or self.boundary_index_sha256 != self._source.boundary_index_sha256
            or self.missing_site_count != len(self.dispositions)
            or self.register_operand_count
            != sum(row[1] for row in self.object_family_counts)
            or self.base_index_memory_operand_count
            != sum(row[2] for row in self.object_family_counts)
            or self.rip_relative_memory_operand_count
            != sum(row[3] for row in self.object_family_counts)
            or sum((
                self.register_operand_count,
                self.base_index_memory_operand_count,
                self.rip_relative_memory_operand_count,
            ))
            != self.missing_site_count
            or self.exact_gap_census_complete is not True
            or self.logarithmic_row_lookup is not True
            or self.non_authoritative is not True
            or any(getattr(self, name) is not False for name in _FALSE_FLAGS)
            or self.post_root_slot_immutability_bound
            is not getattr(
                self._source,
                "post_root_slot_immutability_bound",
                False,
            )
            or self.resolver_causality_bound is not resolver_rules
            or self.every_resolver_rule_retained is not resolver_rules
            or self.target_inference_performed is not False
            or self.schema_version != schema_version
            or self.backend != backend
            or self.census_sha256 != _sha(self._unsigned_bytes(deadline))
        ):
            _fail("missing operand census is stale or forged")
        return state

    def digest(self, deadline_monotonic: float | None = None) -> str:
        return _sha(self.canonical_bytes(deadline_monotonic))

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("MissingOperandCensus cannot be serialized")


def bind_missing_operand_census(
    source: PartitionedReachabilityContract,
    *,
    deadline_monotonic: float | None = None,
) -> MissingOperandCensus:
    """Classify every exact reached G6I7 gap without inventing target rules."""

    deadline = _deadline(deadline_monotonic)
    return MissingOperandCensus(_TOKEN, source, _components(source, deadline))


__all__ = [
    "BACKEND",
    "ORDINARY_PLT_BACKEND",
    "ORDINARY_PLT_SCHEMA_VERSION",
    "RESOLVER_RULE_BACKEND",
    "RESOLVER_RULE_SCHEMA_VERSION",
    "MissingOperandCensus",
    "MissingOperandCensusError",
    "MissingOperandDisposition",
    "SCHEMA_VERSION",
    "bind_missing_operand_census",
]
