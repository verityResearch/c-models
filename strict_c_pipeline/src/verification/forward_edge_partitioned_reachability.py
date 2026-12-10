"""G6I7 held-object partition contract for over-cap fixed-point reachability.

The historical decoder and G6I walks retain their exact global 100,000-row
limit.  This additive capability binds one shard to each immutable closure
object, keeps that same limit per shard, and separately bounds aggregate
coordination at 250,000 rows.  It conserves every G6I6 rule and explicit
cross-object target but exposes no spans, graph, history, or verifier authority.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
import json
import math
import re
import struct
import threading
import time
from typing import NoReturn
import weakref

from .forward_edge_guarded_rule_reachability import (
    GuardedRuleReachabilityInventory,
)
from .forward_edge_independent_rule_reachability import (
    IndependentRuleReachabilityInventory,
    MAX_DIAGNOSTIC_DECODED_INSTRUCTIONS,
)
from .forward_edge_live_decoder import (
    IndirectSiteRule,
    MAX_DECODED_INSTRUCTIONS,
    MAX_OBJECTS,
)
from .forward_edge_local_guarded_reachability import (
    LocalGuardedReachabilityInventory,
)
from .forward_edge_ordinary_plt_rule_reachability import (
    OrdinaryPltRuleReachabilityInventory,
)
from .forward_edge_missing_rip_resolver_rule_reachability import (
    MissingRipResolverRuleReachabilityInventory,
)
from .forward_edge_object_closure import ET_DYN, ET_EXEC
from .forward_edge_streaming_index import (
    PackedBoundarySnapshot,
    _ROW,
)


SCHEMA_VERSION = 1
BACKEND = "held-object-partitioned-reachability-x86_64-v1"
ORDINARY_PLT_SCHEMA_VERSION = 2
ORDINARY_PLT_BACKEND = (
    "held-object-partitioned-ordinary-plt-reachability-x86_64-v2"
)
RESOLVER_RULE_SCHEMA_VERSION = 3
RESOLVER_RULE_BACKEND = (
    "held-object-partitioned-resolver-rule-reachability-x86_64-v3"
)
PARTITION_ROW_CAPACITY = MAX_DECODED_INSTRUCTIONS
AGGREGATE_ROW_CAPACITY = MAX_DIAGNOSTIC_DECODED_INSTRUCTIONS
MAX_CANONICAL_BYTES = 8 * 1024 * 1024
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_TOKEN = object()
_MINT_LOCK = threading.Lock()
_MINTS: dict[
    int,
    tuple[weakref.ReferenceType[object], object, tuple[object, ...], bytes],
] = {}


class PartitionedReachabilityError(RuntimeError):
    """Held-object partition capacity or provenance failed closed."""


def _fail(message: str) -> NoReturn:
    raise PartitionedReachabilityError(message)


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
        _fail("partitioned reachability deadline expired")
    return result


def _check(deadline: float | None) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        _fail("partitioned reachability deadline expired")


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
                _fail("partitioned reachability exceeds canonical byte capacity")
            result.extend(raw)
    except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
        raise PartitionedReachabilityError(
            "partitioned reachability is not canonical JSON"
        ) from exc
    _check(deadline)
    return bytes(result)


def _canonical_state(
    contract_sha256: str,
    unsigned: bytes,
    deadline: float | None = None,
) -> bytes:
    digest = _canonical_bytes(contract_sha256, deadline)
    prefix = b'{"contract_sha256":' + digest + b',"payload":'
    if len(unsigned) > MAX_CANONICAL_BYTES - len(prefix) - 1:
        _fail("partitioned reachability exceeds canonical byte capacity")
    result = prefix + unsigned + b"}"
    _check(deadline)
    return result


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
            _fail("partitioned reachability mint identity collided")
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


def _snapshot_state(snapshot: PackedBoundarySnapshot) -> tuple[object, ...]:
    try:
        snapshot.__post_init__()
    except ValueError as exc:
        raise PartitionedReachabilityError(
            "partition boundary snapshot is stale"
        ) from exc
    return (
        snapshot.object_index,
        snapshot.canonical_path,
        snapshot.elf_type,
        snapshot.elf_sha256,
        snapshot.row_count,
        snapshot.packed_rows,
        snapshot.packed_rows_sha256,
    )


def _rule_state(rule: IndirectSiteRule) -> tuple[object, ...]:
    try:
        rule.__post_init__()
    except ValueError as exc:
        raise PartitionedReachabilityError("partition rule is stale") from exc
    return (
        rule.site.object_index,
        rule.site.virtual_address,
        rule.terminator,
        tuple(
            (target.object_index, target.virtual_address)
            for target in rule.allowed_targets
        ),
        rule.authority_kind,
        rule.authority_source_sha256,
        rule.authority_pin_sha256,
    )


def _contains_boundary(snapshot: PackedBoundarySnapshot, address: int) -> bool:
    low = 0
    high = snapshot.row_count
    while low < high:
        middle = (low + high) // 2
        observed = struct.unpack_from(">Q", snapshot.packed_rows, middle * _ROW.size)[0]
        if observed < address:
            low = middle + 1
        else:
            high = middle
    return bool(
        low < snapshot.row_count
        and struct.unpack_from(">Q", snapshot.packed_rows, low * _ROW.size)[0]
        == address
    )


@dataclass(frozen=True, order=True, slots=True)
class ReachabilityObjectPartition:
    """Capacity and conservation row for one exact held closure object."""

    object_index: int
    canonical_path: str
    elf_type: int
    elf_sha256: str
    boundary_row_count: int
    boundary_rows_sha256: str
    reachable_row_count: int
    row_capacity: int
    row_capacity_headroom: int
    root_count: int
    reachable_indirect_site_count: int
    bound_indirect_site_count: int
    missing_independent_rule_count: int
    owned_rule_count: int
    used_owned_rule_count: int
    unused_owned_rule_count: int
    outbound_cross_partition_target_count: int

    def __post_init__(self) -> None:
        integers = (
            self.object_index,
            self.elf_type,
            self.boundary_row_count,
            self.reachable_row_count,
            self.row_capacity,
            self.row_capacity_headroom,
            self.root_count,
            self.reachable_indirect_site_count,
            self.bound_indirect_site_count,
            self.missing_independent_rule_count,
            self.owned_rule_count,
            self.used_owned_rule_count,
            self.unused_owned_rule_count,
            self.outbound_cross_partition_target_count,
        )
        if (
            any(type(value) is not int for value in integers)
            or not 0 <= self.object_index < MAX_OBJECTS
            or type(self.canonical_path) is not str
            or not self.canonical_path.startswith("/")
            or self.elf_type not in {ET_EXEC, ET_DYN}
            or type(self.elf_sha256) is not str
            or _SHA256_RE.fullmatch(self.elf_sha256) is None
            or type(self.boundary_rows_sha256) is not str
            or _SHA256_RE.fullmatch(self.boundary_rows_sha256) is None
            or self.boundary_row_count < self.reachable_row_count
            or not 0 < self.reachable_row_count <= self.row_capacity
            or self.row_capacity
            not in {PARTITION_ROW_CAPACITY, AGGREGATE_ROW_CAPACITY}
            or self.row_capacity_headroom
            != self.row_capacity - self.reachable_row_count
            or self.root_count < 0
            or self.reachable_indirect_site_count < 0
            or self.bound_indirect_site_count < 0
            or self.missing_independent_rule_count < 0
            or self.reachable_indirect_site_count
            != self.bound_indirect_site_count
            + self.missing_independent_rule_count
            or self.owned_rule_count < 0
            or self.used_owned_rule_count < 0
            or self.unused_owned_rule_count < 0
            or self.owned_rule_count
            != self.used_owned_rule_count + self.unused_owned_rule_count
            or self.outbound_cross_partition_target_count < 0
        ):
            raise ValueError("reachability object partition is malformed")

    def canonical_payload(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "boundary_row_count": self.boundary_row_count,
            "boundary_rows_sha256": self.boundary_rows_sha256,
            "bound_indirect_site_count": self.bound_indirect_site_count,
            "canonical_path": self.canonical_path,
            "elf_sha256": self.elf_sha256,
            "elf_type": "ET_EXEC" if self.elf_type == ET_EXEC else "ET_DYN",
            "missing_independent_rule_count": self.missing_independent_rule_count,
            "object_index": self.object_index,
            "outbound_cross_partition_target_count": (
                self.outbound_cross_partition_target_count
            ),
            "owned_rule_count": self.owned_rule_count,
            "reachable_indirect_site_count": self.reachable_indirect_site_count,
            "reachable_row_count": self.reachable_row_count,
            "root_count": self.root_count,
            "row_capacity": self.row_capacity,
            "row_capacity_headroom": self.row_capacity_headroom,
            "unused_owned_rule_count": self.unused_owned_rule_count,
            "used_owned_rule_count": self.used_owned_rule_count,
        }


@dataclass(frozen=True, order=True, slots=True)
class ReachabilityRankPartition:
    """One deterministic <=100k slice of an object's reached-row order."""

    object_index: int
    partition_index: int
    partition_count: int
    reachable_rank_start: int
    reachable_rank_end: int
    reachable_row_count: int
    row_capacity: int
    row_capacity_headroom: int

    def __post_init__(self) -> None:
        values = (
            self.object_index,
            self.partition_index,
            self.partition_count,
            self.reachable_rank_start,
            self.reachable_rank_end,
            self.reachable_row_count,
            self.row_capacity,
            self.row_capacity_headroom,
        )
        if (
            any(type(value) is not int for value in values)
            or not 0 <= self.object_index < MAX_OBJECTS
            or self.partition_count <= 0
            or not 0 <= self.partition_index < self.partition_count
            or self.reachable_rank_start < 0
            or self.reachable_rank_end
            != self.reachable_rank_start + self.reachable_row_count
            or not 0 < self.reachable_row_count <= PARTITION_ROW_CAPACITY
            or self.row_capacity != PARTITION_ROW_CAPACITY
            or self.row_capacity_headroom
            != self.row_capacity - self.reachable_row_count
        ):
            raise ValueError("reachability rank partition is malformed")

    def canonical_payload(self) -> dict[str, int]:
        self.__post_init__()
        return {
            "object_index": self.object_index,
            "partition_count": self.partition_count,
            "partition_index": self.partition_index,
            "reachable_rank_end": self.reachable_rank_end,
            "reachable_rank_start": self.reachable_rank_start,
            "reachable_row_count": self.reachable_row_count,
            "row_capacity": self.row_capacity,
            "row_capacity_headroom": self.row_capacity_headroom,
        }


_FALSE_FLAGS = (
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


_Inventory = (
    LocalGuardedReachabilityInventory
    | OrdinaryPltRuleReachabilityInventory
    | MissingRipResolverRuleReachabilityInventory
)


def _inventory_modes(inventory: _Inventory) -> tuple[bool, bool, bool]:
    ordinary = type(inventory) is OrdinaryPltRuleReachabilityInventory
    resolver = type(inventory) is MissingRipResolverRuleReachabilityInventory
    return ordinary, resolver, ordinary or resolver


def _schema_backend(inventory: _Inventory) -> tuple[int, str]:
    ordinary, resolver, _ranked = _inventory_modes(inventory)
    if resolver:
        return RESOLVER_RULE_SCHEMA_VERSION, RESOLVER_RULE_BACKEND
    if ordinary:
        return ORDINARY_PLT_SCHEMA_VERSION, ORDINARY_PLT_BACKEND
    return SCHEMA_VERSION, BACKEND


def _inventory_original(
    inventory: _Inventory,
) -> IndependentRuleReachabilityInventory:
    if type(inventory) is MissingRipResolverRuleReachabilityInventory:
        ordinary = inventory._previous
        if type(ordinary) is not OrdinaryPltRuleReachabilityInventory:
            _fail("partitioned reachability retained G6I9C type differs")
        local = ordinary._previous
        if type(local) is not LocalGuardedReachabilityInventory:
            _fail("partitioned reachability retained G6I6 type differs")
        previous = local._previous
    elif type(inventory) is OrdinaryPltRuleReachabilityInventory:
        local = inventory._previous
        if type(local) is not LocalGuardedReachabilityInventory:
            _fail("partitioned reachability retained G6I6 type differs")
        previous = local._previous
    elif type(inventory) is LocalGuardedReachabilityInventory:
        previous = inventory._previous
    else:
        raise TypeError("inventory must be one exact supported inventory")
    if type(previous) is not GuardedRuleReachabilityInventory:
        _fail("partitioned reachability G6I5 source type differs")
    original = previous._previous
    if type(original) is not IndependentRuleReachabilityInventory:
        _fail("partitioned reachability G6I source type differs")
    return original


def _components(
    inventory: _Inventory,
    deadline: float | None,
) -> tuple[
    tuple[ReachabilityObjectPartition, ...],
    tuple[ReachabilityRankPartition, ...],
    tuple[tuple[int, int, int, int], ...],
    tuple[IndirectSiteRule, ...],
    tuple[PackedBoundarySnapshot, ...],
    tuple[tuple[object, ...], ...],
    tuple[tuple[object, ...], ...],
    bytes,
    str,
]:
    original = _inventory_original(inventory)
    _ordinary_plt, resolver_rules, ranked = _inventory_modes(inventory)
    _check(deadline)
    source = original._source
    snapshots = source.snapshots
    rules = inventory._rules
    if (
        type(snapshots) is not tuple
        or not snapshots
        or len(snapshots) > MAX_OBJECTS
        or any(type(item) is not PackedBoundarySnapshot for item in snapshots)
        or tuple(item.object_index for item in snapshots)
        != tuple(range(len(snapshots)))
        or len(inventory.reachable_row_counts) != len(snapshots)
        or type(rules) is not tuple
        or any(type(rule) is not IndirectSiteRule for rule in rules)
        or rules != tuple(sorted(rules))
        or len({rule.site for rule in rules}) != len(rules)
        or inventory.production_row_capacity != PARTITION_ROW_CAPACITY
        or inventory.diagnostic_row_capacity != AGGREGATE_ROW_CAPACITY
        or inventory.reachable_row_count <= PARTITION_ROW_CAPACITY
        or inventory.reachable_row_count > AGGREGATE_ROW_CAPACITY
        or inventory.production_capacity_satisfied is not False
        or inventory.non_authoritative is not True
        or any(getattr(inventory, name) is not False for name in _FALSE_FLAGS)
        or (
            ranked
            and inventory.post_root_slot_immutability_bound is not True
        )
        or (
            resolver_rules
            and (
                inventory.resolver_causality_bound is not True
                or inventory.every_resolver_rule_retained is not True
                or inventory.target_inference_performed is not False
            )
        )
    ):
        _fail("partitioned reachability source shape or capacity differs")
    snapshot_states = tuple(_snapshot_state(item) for item in snapshots)
    rule_states = tuple(_rule_state(rule) for rule in rules)
    rule_sha256s = tuple(rule.digest() for rule in rules)
    if (
        rule_sha256s != inventory.rule_sha256s
        or len(set(rule_sha256s)) != len(rule_sha256s)
        or set(inventory.used_rule_sha256s) & set(inventory.unused_rule_sha256s)
        or set(inventory.used_rule_sha256s)
        | set(inventory.unused_rule_sha256s)
        != set(rule_sha256s)
    ):
        _fail("partitioned reachability does not conserve every rule")
    used = frozenset(inventory.used_rule_sha256s)
    unused = frozenset(inventory.unused_rule_sha256s)
    roots = source.roots
    if (
        type(roots) is not tuple
        or any(
            root.object_index < 0 or root.object_index >= len(snapshots)
            for root in roots
        )
        or any(
            row.site.object_index < 0
            or row.site.object_index >= len(snapshots)
            for row in inventory.dispositions
        )
    ):
        _fail("partitioned reachability roots or dispositions leave the closure")

    cross_targets: list[tuple[int, int, int, int]] = []
    for ordinal, rule in enumerate(rules):
        if ordinal % 32 == 0:
            _check(deadline)
        if (
            rule.site.object_index < 0
            or rule.site.object_index >= len(snapshots)
            or not _contains_boundary(
                snapshots[rule.site.object_index], rule.site.virtual_address
            )
        ):
            _fail("partitioned rule site is not a retained source boundary")
        for target in rule.allowed_targets:
            if (
                target.object_index < 0
                or target.object_index >= len(snapshots)
                or not _contains_boundary(
                    snapshots[target.object_index], target.virtual_address
                )
            ):
                _fail("partitioned rule target is not a retained target boundary")
            if target.object_index != rule.site.object_index:
                cross_targets.append((
                    rule.site.object_index,
                    rule.site.virtual_address,
                    target.object_index,
                    target.virtual_address,
                ))
    canonical_cross_targets = tuple(sorted(cross_targets))
    if len(set(canonical_cross_targets)) != len(canonical_cross_targets):
        _fail("partitioned cross-object targets are duplicated")

    partitions: list[ReachabilityObjectPartition] = []
    rank_partitions: list[ReachabilityRankPartition] = []
    for object_index, (snapshot, reachable_count) in enumerate(
        zip(snapshots, inventory.reachable_row_counts, strict=True)
    ):
        _check(deadline)
        if (
            type(reachable_count) is not int
            or not 0 < reachable_count
            <= (
                AGGREGATE_ROW_CAPACITY
                if ranked
                else PARTITION_ROW_CAPACITY
            )
            or reachable_count > snapshot.row_count
        ):
            _fail("held-object reachability partition exceeds row capacity")
        object_dispositions = tuple(
            row
            for row in inventory.dispositions
            if row.site.object_index == object_index
        )
        object_rules = tuple(
            (rule, digest)
            for rule, digest in zip(rules, rule_sha256s, strict=True)
            if rule.site.object_index == object_index
        )
        object_row_capacity = (
            AGGREGATE_ROW_CAPACITY
            if ranked
            else PARTITION_ROW_CAPACITY
        )
        partitions.append(ReachabilityObjectPartition(
            object_index=object_index,
            canonical_path=snapshot.canonical_path,
            elf_type=snapshot.elf_type,
            elf_sha256=snapshot.elf_sha256,
            boundary_row_count=snapshot.row_count,
            boundary_rows_sha256=snapshot.packed_rows_sha256,
            reachable_row_count=reachable_count,
            row_capacity=object_row_capacity,
            row_capacity_headroom=object_row_capacity - reachable_count,
            root_count=sum(root.object_index == object_index for root in roots),
            reachable_indirect_site_count=len(object_dispositions),
            bound_indirect_site_count=sum(
                row.status == "bound" for row in object_dispositions
            ),
            missing_independent_rule_count=sum(
                row.status == "missing_family" for row in object_dispositions
            ),
            owned_rule_count=len(object_rules),
            used_owned_rule_count=sum(digest in used for _rule, digest in object_rules),
            unused_owned_rule_count=sum(
                digest in unused for _rule, digest in object_rules
            ),
            outbound_cross_partition_target_count=sum(
                source_index == object_index
                for source_index, _source_address, _target_index, _target_address
                in canonical_cross_targets
            ),
        ))
        if ranked:
            shard_count = (
                reachable_count + PARTITION_ROW_CAPACITY - 1
            ) // PARTITION_ROW_CAPACITY
            for shard_index in range(shard_count):
                rank_start = shard_index * PARTITION_ROW_CAPACITY
                shard_rows = min(
                    PARTITION_ROW_CAPACITY,
                    reachable_count - rank_start,
                )
                rank_partitions.append(ReachabilityRankPartition(
                    object_index=object_index,
                    partition_index=shard_index,
                    partition_count=shard_count,
                    reachable_rank_start=rank_start,
                    reachable_rank_end=rank_start + shard_rows,
                    reachable_row_count=shard_rows,
                    row_capacity=PARTITION_ROW_CAPACITY,
                    row_capacity_headroom=(
                        PARTITION_ROW_CAPACITY - shard_rows
                    ),
                ))
    result = tuple(partitions)
    canonical_rank_partitions = tuple(rank_partitions)
    if (
        result != tuple(sorted(result))
        or tuple(item.object_index for item in result)
        != tuple(range(len(snapshots)))
        or sum(item.reachable_row_count for item in result)
        != inventory.reachable_row_count
        or sum(item.reachable_indirect_site_count for item in result)
        != inventory.reachable_indirect_site_count
        or sum(item.bound_indirect_site_count for item in result)
        != inventory.bound_indirect_site_count
        or sum(item.missing_independent_rule_count for item in result)
        != inventory.missing_independent_rule_count
        or sum(item.owned_rule_count for item in result) != len(rules)
        or sum(item.used_owned_rule_count for item in result) != len(used)
        or sum(item.unused_owned_rule_count for item in result) != len(unused)
        or sum(item.outbound_cross_partition_target_count for item in result)
        != len(canonical_cross_targets)
    ):
        _fail("held-object partitions do not conserve G6I6 components")
    if ranked and (
        not canonical_rank_partitions
        or canonical_rank_partitions
        != tuple(sorted(canonical_rank_partitions))
        or sum(
            row.reachable_row_count for row in canonical_rank_partitions
        )
        != inventory.reachable_row_count
        or any(
            sum(
                row.reachable_row_count
                for row in canonical_rank_partitions
                if row.object_index == partition.object_index
            )
            != partition.reachable_row_count
            for partition in result
        )
    ):
        _fail("ordinary PLT reached-rank partitions do not conserve rows")
    if not ranked and canonical_rank_partitions:
        _fail("historical partition contract gained reached-rank shards")
    _check(deadline)
    inventory_bytes = inventory.canonical_bytes(deadline)
    if (
        tuple(_snapshot_state(item) for item in snapshots) != snapshot_states
        or tuple(_rule_state(rule) for rule in rules) != rule_states
        or inventory._rules is not rules
        or original._source is not source
    ):
        _fail("partitioned reachability source changed during binding")
    return (
        result,
        canonical_rank_partitions,
        canonical_cross_targets,
        rules,
        snapshots,
        snapshot_states,
        rule_states,
        inventory_bytes,
        source.index_sha256,
    )


def _validate_retained_sources(
    contract: "PartitionedReachabilityContract",
    deadline: float | None,
) -> tuple[bytes, tuple[tuple[object, ...], ...], tuple[tuple[object, ...], ...]]:
    """Revalidate G6I7's exact retained inputs without rebuilding boundary sets."""

    inventory = contract._inventory
    original = _inventory_original(inventory)
    inventory_bytes = inventory.canonical_bytes(deadline)
    source = original._source
    snapshots = source.snapshots
    rules = inventory._rules
    snapshot_states = tuple(_snapshot_state(item) for item in snapshots)
    rule_states = tuple(_rule_state(item) for item in rules)
    cross_targets = tuple(sorted(
        (
            rule.site.object_index,
            rule.site.virtual_address,
            target.object_index,
            target.virtual_address,
        )
        for rule in rules
        for target in rule.allowed_targets
        if target.object_index != rule.site.object_index
    ))
    for ordinal, partition in enumerate(contract.partitions):
        if ordinal % 32 == 0:
            _check(deadline)
        try:
            partition.__post_init__()
        except ValueError as exc:
            raise PartitionedReachabilityError(
                "partitioned reachability retained partition is stale"
            ) from exc
    for ordinal, partition in enumerate(contract.reachable_rank_partitions):
        if ordinal % 32 == 0:
            _check(deadline)
        try:
            partition.__post_init__()
        except ValueError as exc:
            raise PartitionedReachabilityError(
                "partitioned reachability retained rank partition is stale"
            ) from exc
    if (
        snapshots is not contract._snapshots
        or rules is not contract._rules
        or snapshot_states != contract._snapshot_states
        or rule_states != contract._rule_states
        or inventory_bytes != contract._inventory_bytes
        or source.index_sha256 != contract.boundary_index_sha256
        or cross_targets != contract.cross_partition_targets
        or tuple(item.object_index for item in contract.partitions)
        != tuple(range(len(snapshots)))
    ):
        _fail("partitioned reachability retained source identity differs")
    _check(deadline)
    return inventory_bytes, snapshot_states, rule_states


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class PartitionedReachabilityContract:
    """Builder-minted G6I7 object-shard capacity and conservation evidence."""

    source_inventory_sha256: str
    boundary_index_sha256: str
    rule_sha256s: tuple[str, ...]
    partitions: tuple[ReachabilityObjectPartition, ...]
    reachable_rank_partitions: tuple[ReachabilityRankPartition, ...]
    cross_partition_targets: tuple[tuple[int, int, int, int], ...]
    partition_count: int
    reachable_rank_partition_count: int
    reachable_row_count: int
    aggregate_row_capacity: int
    aggregate_row_capacity_headroom: int
    maximum_partition_row_count: int
    minimum_partition_row_capacity_headroom: int
    cross_partition_target_count: int
    all_rules_retained: bool
    object_partition_complete: bool
    reachable_rank_partition_complete: bool
    production_partition_capacity_satisfied: bool
    post_root_slot_immutability_bound: bool
    resolver_causality_bound: bool
    every_resolver_rule_retained: bool
    target_inference_performed: bool
    boundary_reachability_complete: bool
    independent_indirect_rules_complete: bool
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
    contract_sha256: str
    _inventory: _Inventory = field(repr=False, compare=False)
    _rules: tuple[IndirectSiteRule, ...] = field(repr=False, compare=False)
    _snapshots: tuple[PackedBoundarySnapshot, ...] = field(repr=False, compare=False)
    _snapshot_states: tuple[tuple[object, ...], ...] = field(repr=False, compare=False)
    _rule_states: tuple[tuple[object, ...], ...] = field(repr=False, compare=False)
    _inventory_bytes: bytes = field(repr=False, compare=False)
    _state: bytes = field(repr=False, compare=False)
    _witness: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        inventory: _Inventory,
        components: tuple[object, ...],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("PartitionedReachabilityContract is builder-minted")
        (
            partitions,
            rank_partitions,
            cross_targets,
            rules,
            snapshots,
            snapshot_states,
            rule_states,
            inventory_bytes,
            index_sha256,
        ) = components
        _ordinary_plt, resolver_rules, ranked = _inventory_modes(inventory)
        schema_version, backend = _schema_backend(inventory)
        values: dict[str, object] = {
            "source_inventory_sha256": inventory.inventory_sha256,
            "boundary_index_sha256": index_sha256,
            "rule_sha256s": inventory.rule_sha256s,
            "partitions": partitions,
            "reachable_rank_partitions": rank_partitions,
            "cross_partition_targets": cross_targets,
            "partition_count": len(partitions),
            "reachable_rank_partition_count": len(rank_partitions),
            "reachable_row_count": inventory.reachable_row_count,
            "aggregate_row_capacity": AGGREGATE_ROW_CAPACITY,
            "aggregate_row_capacity_headroom": (
                AGGREGATE_ROW_CAPACITY - inventory.reachable_row_count
            ),
            "maximum_partition_row_count": max(
                row.reachable_row_count
                for row in (rank_partitions if ranked else partitions)
            ),
            "minimum_partition_row_capacity_headroom": min(
                row.row_capacity_headroom
                for row in (rank_partitions if ranked else partitions)
            ),
            "cross_partition_target_count": len(cross_targets),
            "all_rules_retained": True,
            "object_partition_complete": True,
            "reachable_rank_partition_complete": ranked,
            "production_partition_capacity_satisfied": True,
            "post_root_slot_immutability_bound": ranked,
            "resolver_causality_bound": resolver_rules,
            "every_resolver_rule_retained": resolver_rules,
            "target_inference_performed": False,
            **{name: False for name in _FALSE_FLAGS},
            "non_authoritative": True,
            "schema_version": schema_version,
            "backend": backend,
            "contract_sha256": "",
            "_inventory": inventory,
            "_rules": rules,
            "_snapshots": snapshots,
            "_snapshot_states": snapshot_states,
            "_rule_states": rule_states,
            "_inventory_bytes": inventory_bytes,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        unsigned = self._unsigned_bytes()
        object.__setattr__(self, "contract_sha256", _sha(unsigned))
        state = _canonical_state(self.contract_sha256, unsigned)
        object.__setattr__(self, "_state", state)
        object.__setattr__(self, "_witness", _retain(self, self._sources(), state))

    def _sources(self) -> tuple[object, ...]:
        return (
            self._inventory,
            self._rules,
            self._snapshots,
            self._snapshot_states,
            self._rule_states,
            self._inventory_bytes,
            self.partitions,
            self.reachable_rank_partitions,
            self.cross_partition_targets,
            self.rule_sha256s,
            self.contract_sha256,
            self._state,
        )

    def _payload(self) -> dict[str, object]:
        flags = {
            **{name: getattr(self, name) for name in _FALSE_FLAGS},
            "all_rules_retained": self.all_rules_retained,
            "non_authoritative": self.non_authoritative,
            "object_partition_complete": self.object_partition_complete,
            "production_partition_capacity_satisfied": (
                self.production_partition_capacity_satisfied
            ),
        }
        if self.post_root_slot_immutability_bound:
            flags["post_root_slot_immutability_bound"] = True
            flags["reachable_rank_partition_complete"] = (
                self.reachable_rank_partition_complete
            )
        if self.resolver_causality_bound:
            flags["resolver_causality_bound"] = True
            flags["every_resolver_rule_retained"] = (
                self.every_resolver_rule_retained
            )
            flags["target_inference_performed"] = (
                self.target_inference_performed
            )
        payload = {
            "aggregate_row_capacity": self.aggregate_row_capacity,
            "aggregate_row_capacity_headroom": self.aggregate_row_capacity_headroom,
            "backend": self.backend,
            "boundary_index_sha256": self.boundary_index_sha256,
            "cross_partition_target_count": self.cross_partition_target_count,
            "cross_partition_targets": [list(row) for row in self.cross_partition_targets],
            "flags": flags,
            "maximum_partition_row_count": self.maximum_partition_row_count,
            "minimum_partition_row_capacity_headroom": (
                self.minimum_partition_row_capacity_headroom
            ),
            "partition_count": self.partition_count,
            "partitions": [row.canonical_payload() for row in self.partitions],
            "reachable_row_count": self.reachable_row_count,
            "rule_sha256s": list(self.rule_sha256s),
            "schema_version": self.schema_version,
            "source_inventory_sha256": self.source_inventory_sha256,
        }
        if self.post_root_slot_immutability_bound:
            payload["reachable_rank_partition_count"] = (
                self.reachable_rank_partition_count
            )
            payload["reachable_rank_partitions"] = [
                row.canonical_payload()
                for row in self.reachable_rank_partitions
            ]
        return payload

    def _unsigned_bytes(self, deadline: float | None = None) -> bytes:
        return _canonical_bytes(self._payload(), deadline)

    def _state_bytes(self, deadline: float | None = None) -> bytes:
        return _canonical_state(
            self.contract_sha256,
            self._unsigned_bytes(deadline),
            deadline,
        )

    def canonical_bytes(self, deadline_monotonic: float | None = None) -> bytes:
        deadline = _deadline(deadline_monotonic)
        inventory_bytes, snapshot_states, rule_states = (
            _validate_retained_sources(self, deadline)
        )
        unsigned = self._unsigned_bytes(deadline)
        state = _canonical_state(self.contract_sha256, unsigned, deadline)
        _ordinary_plt, resolver_rules, ranked = _inventory_modes(
            self._inventory
        )
        schema_version, backend = _schema_backend(self._inventory)
        if (
            type(self) is not PartitionedReachabilityContract
            or not _current(self, self._witness, self._sources(), state)
            or not hmac.compare_digest(self._state, state)
            or inventory_bytes != self._inventory_bytes
            or snapshot_states != self._snapshot_states
            or rule_states != self._rule_states
            or self.source_inventory_sha256 != self._inventory.inventory_sha256
            or self.rule_sha256s != self._inventory.rule_sha256s
            or self.partition_count != len(self.partitions)
            or self.reachable_rank_partition_count
            != len(self.reachable_rank_partitions)
            or self.reachable_row_count
            != sum(row.reachable_row_count for row in self.partitions)
            or self.aggregate_row_capacity != AGGREGATE_ROW_CAPACITY
            or self.aggregate_row_capacity_headroom
            != self.aggregate_row_capacity - self.reachable_row_count
            or self.maximum_partition_row_count
            != max(
                row.reachable_row_count
                for row in (
                    self.reachable_rank_partitions
                    if ranked
                    else self.partitions
                )
            )
            or self.minimum_partition_row_capacity_headroom
            != min(
                row.row_capacity_headroom
                for row in (
                    self.reachable_rank_partitions
                    if ranked
                    else self.partitions
                )
            )
            or self.cross_partition_target_count
            != len(self.cross_partition_targets)
            or any(
                getattr(self, name) is not True
                for name in (
                    "all_rules_retained",
                    "object_partition_complete",
                    "production_partition_capacity_satisfied",
                    "non_authoritative",
                )
            )
            or any(getattr(self, name) is not False for name in _FALSE_FLAGS)
            or self.post_root_slot_immutability_bound is not ranked
            or self.reachable_rank_partition_complete is not ranked
            or bool(self.reachable_rank_partitions) is not ranked
            or self.resolver_causality_bound is not resolver_rules
            or self.every_resolver_rule_retained is not resolver_rules
            or self.target_inference_performed is not False
            or self.schema_version != schema_version
            or self.backend != backend
            or self.contract_sha256 != _sha(unsigned)
        ):
            _fail("partitioned reachability contract is stale or forged")
        return unsigned

    def digest(self, deadline_monotonic: float | None = None) -> str:
        return _sha(self.canonical_bytes(deadline_monotonic))

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("PartitionedReachabilityContract cannot be serialized")


def bind_partitioned_reachability(
    inventory: _Inventory,
    *,
    deadline_monotonic: float | None = None,
) -> PartitionedReachabilityContract:
    """Bind G6I6 into exact held-object capacity and conservation shards."""

    deadline = _deadline(deadline_monotonic)
    components = _components(inventory, deadline)
    return PartitionedReachabilityContract(_TOKEN, inventory, components)


__all__ = [
    "AGGREGATE_ROW_CAPACITY",
    "BACKEND",
    "ORDINARY_PLT_BACKEND",
    "ORDINARY_PLT_SCHEMA_VERSION",
    "RESOLVER_RULE_BACKEND",
    "RESOLVER_RULE_SCHEMA_VERSION",
    "PARTITION_ROW_CAPACITY",
    "PartitionedReachabilityContract",
    "PartitionedReachabilityError",
    "ReachabilityObjectPartition",
    "ReachabilityRankPartition",
    "SCHEMA_VERSION",
    "bind_partitioned_reachability",
]
