"""Hostile tests for the G6I7 held-object partition contract."""

from __future__ import annotations

import hashlib
import pickle
from types import SimpleNamespace

import pytest

from src.verification import forward_edge_partitioned_reachability as partitioned
from src.verification.forward_edge_guarded_rule_reachability import (
    GuardedRuleReachabilityInventory,
)
from src.verification.forward_edge_independent_rule_reachability import (
    IndependentRuleReachabilityInventory,
    IndirectSiteDisposition,
)
from src.verification.forward_edge_live_decoder import (
    IndirectSiteRule,
    MAX_DECODED_INSTRUCTIONS,
    ObjectRelativeLocation,
    derive_indirect_site_authority_pin,
)
from src.verification.forward_edge_local_guarded_reachability import (
    LocalGuardedReachabilityInventory,
)
from src.verification.forward_edge_object_closure import ET_DYN, ET_EXEC
from src.verification.forward_edge_ordinary_plt_rule_reachability import (
    OrdinaryPltRuleReachabilityInventory,
)
from src.verification.forward_edge_missing_rip_resolver_rule_reachability import (
    MissingRipResolverRuleReachabilityInventory,
)
from src.verification.forward_edge_streaming_index import (
    PackedBoundarySnapshot,
    _ROW,
    _ROW_DIGEST_DOMAIN,
)


TERMINATORS = (
    "none",
    "call_direct",
    "call_indirect",
    "jump_direct",
    "jump_indirect",
    "conditional",
    "ret",
    "syscall",
    "trap",
)
BASES = (0x400000, 0x700000)


def _snapshot(
    object_index: int,
    count: int,
    *,
    indirect_ordinal: int,
) -> PackedBoundarySnapshot:
    packed = b"".join(
        _ROW.pack(
            BASES[object_index] + ordinal,
            0x1000 + ordinal,
            1,
            TERMINATORS.index(
                "jump_indirect" if ordinal == indirect_ordinal else "ret"
            ),
            0,
            b"\x90" + b"\x00" * 14,
        )
        for ordinal in range(count)
    )
    return PackedBoundarySnapshot(
        object_index=object_index,
        canonical_path=f"/fixture/object-{object_index}",
        elf_type=ET_EXEC if object_index == 0 else ET_DYN,
        elf_sha256=f"{object_index + 1:064x}",
        row_count=count,
        packed_rows=packed,
        packed_rows_sha256=hashlib.sha256(
            _ROW_DIGEST_DOMAIN + packed
        ).hexdigest(),
    )


def _rule(
    site_object: int,
    site_address: int,
    target_object: int,
    target_address: int,
    source_character: str,
) -> IndirectSiteRule:
    site = ObjectRelativeLocation(site_object, site_address)
    targets = (ObjectRelativeLocation(target_object, target_address),)
    source = source_character * 64
    pin = derive_indirect_site_authority_pin(
        authority_source_sha256=source,
        site=site,
        terminator="jump_indirect",
        allowed_targets=targets,
        authority_kind="independent_trusted",
    )
    return IndirectSiteRule(
        site,
        "jump_indirect",
        targets,
        "independent_trusted",
        source,
        pin,
    )


def _inventory(
    monkeypatch: pytest.MonkeyPatch,
    *,
    bad_target: bool = False,
    lose_unused_rule: bool = False,
) -> LocalGuardedReachabilityInventory:
    monkeypatch.setattr(partitioned, "PARTITION_ROW_CAPACITY", 3)
    monkeypatch.setattr(partitioned, "AGGREGATE_ROW_CAPACITY", 8)
    snapshots = (
        _snapshot(0, 3, indirect_ordinal=1),
        _snapshot(1, 2, indirect_ordinal=1),
    )
    first = _rule(
        0,
        BASES[0] + 1,
        1,
        BASES[1] + (99 if bad_target else 0),
        "a",
    )
    second = _rule(1, BASES[1] + 1, 1, BASES[1], "b")
    rules = (first, second)
    digests = tuple(rule.digest() for rule in rules)
    source = SimpleNamespace(
        snapshots=snapshots,
        roots=(
            ObjectRelativeLocation(0, BASES[0]),
            ObjectRelativeLocation(1, BASES[1]),
        ),
        index_sha256="c" * 64,
    )
    original = object.__new__(IndependentRuleReachabilityInventory)
    object.__setattr__(original, "_source", source)
    guarded = object.__new__(GuardedRuleReachabilityInventory)
    object.__setattr__(guarded, "_previous", original)
    inventory = object.__new__(LocalGuardedReachabilityInventory)
    values: dict[str, object] = {
        "_previous": guarded,
        "_rules": rules,
        "inventory_sha256": "d" * 64,
        "rule_sha256s": digests,
        "used_rule_sha256s": (digests[0],),
        "unused_rule_sha256s": () if lose_unused_rule else (digests[1],),
        "dispositions": (
            IndirectSiteDisposition(
                first.site, "jump_indirect", "bound", digests[0]
            ),
            IndirectSiteDisposition(
                ObjectRelativeLocation(1, BASES[1]),
                "jump_indirect",
                "missing_family",
                None,
            ),
        ),
        "reachable_row_counts": (3, 2),
        "reachable_row_count": 5,
        "production_row_capacity": 3,
        "diagnostic_row_capacity": 8,
        "reachable_indirect_site_count": 2,
        "bound_indirect_site_count": 1,
        "missing_independent_rule_count": 1,
        "production_capacity_satisfied": False,
        "non_authoritative": True,
    }
    values.update({name: False for name in partitioned._FALSE_FLAGS})
    for name, value in values.items():
        object.__setattr__(inventory, name, value)
    monkeypatch.setattr(
        LocalGuardedReachabilityInventory,
        "canonical_bytes",
        lambda self, _deadline=None: b"inventory"
        if self is inventory
        else (_ for _ in ()).throw(AssertionError()),
    )
    return inventory


def test_partition_contract_conserves_rules_and_cross_object_targets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inventory = _inventory(monkeypatch)

    result = partitioned.bind_partitioned_reachability(inventory)

    assert result.partition_count == 2
    assert result.reachable_row_count == 5
    assert result.maximum_partition_row_count == 3
    assert result.minimum_partition_row_capacity_headroom == 0
    assert result.aggregate_row_capacity == 8
    assert result.aggregate_row_capacity_headroom == 3
    assert result.cross_partition_target_count == 1
    assert result.cross_partition_targets == (
        (0, BASES[0] + 1, 1, BASES[1]),
    )
    assert [row.owned_rule_count for row in result.partitions] == [1, 1]
    assert [row.used_owned_rule_count for row in result.partitions] == [1, 0]
    assert [row.unused_owned_rule_count for row in result.partitions] == [0, 1]
    assert result.all_rules_retained is True
    assert result.object_partition_complete is True
    assert result.production_partition_capacity_satisfied is True
    assert result.reachable_rank_partition_complete is False
    assert result.reachable_rank_partitions == ()
    assert result.complete_decoder_graph is False
    assert result.verifier_authority is False
    assert result.rollout_authority is False
    assert result.test_evolution_authority is False
    monkeypatch.setattr(
        partitioned,
        "_components",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("canonical access rebuilt all boundary sets")
        ),
    )
    canonical = result.canonical_bytes()
    assert b"reachable_rank_partition" not in canonical
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(result)


def test_partition_contract_additively_binds_post_root_ordinary_plt_inventory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    local = _inventory(monkeypatch)
    source = local._previous._previous._source
    source.snapshots = (
        _snapshot(0, 4, indirect_ordinal=1),
        _snapshot(1, 2, indirect_ordinal=1),
    )
    object.__setattr__(local, "reachable_row_counts", (4, 2))
    object.__setattr__(local, "reachable_row_count", 6)
    inventory = object.__new__(OrdinaryPltRuleReachabilityInventory)
    copied = (
        "inventory_sha256",
        "rule_sha256s",
        "used_rule_sha256s",
        "unused_rule_sha256s",
        "dispositions",
        "reachable_row_counts",
        "reachable_row_count",
        "production_row_capacity",
        "diagnostic_row_capacity",
        "reachable_indirect_site_count",
        "bound_indirect_site_count",
        "missing_independent_rule_count",
        "production_capacity_satisfied",
        "non_authoritative",
        *partitioned._FALSE_FLAGS,
    )
    for name in copied:
        object.__setattr__(inventory, name, getattr(local, name))
    object.__setattr__(inventory, "_previous", local)
    object.__setattr__(inventory, "_rules", local._rules)
    object.__setattr__(inventory, "post_root_slot_immutability_bound", True)
    monkeypatch.setattr(
        OrdinaryPltRuleReachabilityInventory,
        "canonical_bytes",
        lambda self, _deadline=None: b"ordinary"
        if self is inventory
        else (_ for _ in ()).throw(AssertionError()),
    )

    result = partitioned.bind_partitioned_reachability(inventory)

    assert result.schema_version == partitioned.ORDINARY_PLT_SCHEMA_VERSION
    assert result.backend == partitioned.ORDINARY_PLT_BACKEND
    assert result.post_root_slot_immutability_bound is True
    assert result.reachable_rank_partition_complete is True
    assert result.reachable_rank_partition_count == 3
    assert tuple(
        (row.object_index, row.reachable_rank_start, row.reachable_rank_end)
        for row in result.reachable_rank_partitions
    ) == ((0, 0, 3), (0, 3, 4), (1, 0, 2))
    assert result.maximum_partition_row_count == 3
    assert result.partitions[0].reachable_row_count == 4
    assert result.partitions[0].row_capacity == 8
    assert result.independent_indirect_rules_complete is False
    assert result.complete_decoder_graph is False
    assert result.verifier_authority is False
    assert b'"post_root_slot_immutability_bound":true' in result.canonical_bytes()


def test_partition_contract_additively_binds_resolver_rule_inventory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    local = _inventory(monkeypatch)
    source = local._previous._previous._source
    source.snapshots = (
        _snapshot(0, 4, indirect_ordinal=1),
        _snapshot(1, 2, indirect_ordinal=1),
    )
    object.__setattr__(local, "reachable_row_counts", (4, 2))
    object.__setattr__(local, "reachable_row_count", 6)
    copied = (
        "inventory_sha256",
        "rule_sha256s",
        "used_rule_sha256s",
        "unused_rule_sha256s",
        "dispositions",
        "reachable_row_counts",
        "reachable_row_count",
        "production_row_capacity",
        "diagnostic_row_capacity",
        "reachable_indirect_site_count",
        "bound_indirect_site_count",
        "missing_independent_rule_count",
        "production_capacity_satisfied",
        "non_authoritative",
        *partitioned._FALSE_FLAGS,
    )
    ordinary = object.__new__(OrdinaryPltRuleReachabilityInventory)
    for name in copied:
        object.__setattr__(ordinary, name, getattr(local, name))
    object.__setattr__(ordinary, "_previous", local)
    object.__setattr__(ordinary, "_rules", local._rules)
    object.__setattr__(ordinary, "post_root_slot_immutability_bound", True)
    inventory = object.__new__(MissingRipResolverRuleReachabilityInventory)
    for name in copied:
        object.__setattr__(inventory, name, getattr(ordinary, name))
    object.__setattr__(inventory, "_previous", ordinary)
    object.__setattr__(inventory, "_rules", ordinary._rules)
    object.__setattr__(inventory, "post_root_slot_immutability_bound", True)
    object.__setattr__(inventory, "resolver_causality_bound", True)
    object.__setattr__(inventory, "every_resolver_rule_retained", True)
    object.__setattr__(inventory, "target_inference_performed", False)
    monkeypatch.setattr(
        MissingRipResolverRuleReachabilityInventory,
        "canonical_bytes",
        lambda self, _deadline=None: b"resolver"
        if self is inventory
        else (_ for _ in ()).throw(AssertionError()),
    )

    result = partitioned.bind_partitioned_reachability(inventory)

    assert result.schema_version == partitioned.RESOLVER_RULE_SCHEMA_VERSION
    assert result.backend == partitioned.RESOLVER_RULE_BACKEND
    assert result.post_root_slot_immutability_bound is True
    assert result.resolver_causality_bound is True
    assert result.every_resolver_rule_retained is True
    assert result.target_inference_performed is False
    assert result.reachable_rank_partition_complete is True
    assert result.reachable_rank_partition_count == 3
    canonical = result.canonical_bytes()
    assert b'"resolver_causality_bound":true' in canonical
    assert b'"target_inference_performed":false' in canonical

    object.__setattr__(result, "resolver_causality_bound", False)
    with pytest.raises(
        partitioned.PartitionedReachabilityError,
        match="stale or forged",
    ):
        result.canonical_bytes()


def test_partition_contract_rejects_per_object_and_aggregate_overflow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inventory = _inventory(monkeypatch)
    object.__setattr__(inventory, "reachable_row_counts", (4, 1))
    with pytest.raises(
        partitioned.PartitionedReachabilityError,
        match="partition exceeds row capacity",
    ):
        partitioned.bind_partitioned_reachability(inventory)

    inventory = _inventory(monkeypatch)
    monkeypatch.setattr(partitioned, "AGGREGATE_ROW_CAPACITY", 4)
    with pytest.raises(
        partitioned.PartitionedReachabilityError,
        match="source shape or capacity differs",
    ):
        partitioned.bind_partitioned_reachability(inventory)


def test_partition_contract_rejects_lost_rule_and_non_boundary_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lost = _inventory(monkeypatch, lose_unused_rule=True)
    with pytest.raises(
        partitioned.PartitionedReachabilityError,
        match="conserve every rule",
    ):
        partitioned.bind_partitioned_reachability(lost)

    bad_target = _inventory(monkeypatch, bad_target=True)
    with pytest.raises(
        partitioned.PartitionedReachabilityError,
        match="retained target boundary",
    ):
        partitioned.bind_partitioned_reachability(bad_target)


def test_partition_contract_detects_mutation_and_preserves_historical_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = partitioned.bind_partitioned_reachability(_inventory(monkeypatch))
    object.__setattr__(result.partitions[0], "reachable_row_count", 2)
    with pytest.raises(
        (ValueError, partitioned.PartitionedReachabilityError),
    ):
        result.canonical_bytes()
    assert MAX_DECODED_INSTRUCTIONS == 100_000


def test_partition_contract_is_builder_minted() -> None:
    with pytest.raises(TypeError, match="builder-minted"):
        partitioned.PartitionedReachabilityContract(
            object(),
            object(),  # type: ignore[arg-type]
            (),
        )
