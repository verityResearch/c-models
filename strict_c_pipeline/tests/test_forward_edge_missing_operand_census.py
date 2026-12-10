"""Hostile tests for the exact G6I8 missing-operand census."""

from __future__ import annotations

import hashlib
import pickle
from types import SimpleNamespace

import pytest

from src.verification import forward_edge_missing_operand_census as census
from src.verification.forward_edge_independent_rule_reachability import (
    IndirectSiteDisposition,
)
from src.verification.forward_edge_live_decoder import ObjectRelativeLocation
from src.verification.forward_edge_object_closure import ET_DYN, ET_EXEC
from src.verification.forward_edge_partitioned_reachability import (
    PartitionedReachabilityContract,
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
    "none", "call_direct", "call_indirect", "jump_direct",
    "jump_indirect", "conditional", "ret", "syscall", "trap",
)


def _snapshot(
    object_index: int,
    rows: tuple[tuple[int, bytes, str], ...],
) -> PackedBoundarySnapshot:
    packed = b"".join(
        _ROW.pack(
            address,
            0x1000 + ordinal * 16,
            len(raw),
            TERMINATORS.index(terminator),
            0,
            raw + b"\0" * (15 - len(raw)),
        )
        for ordinal, (address, raw, terminator) in enumerate(rows)
    )
    return PackedBoundarySnapshot(
        object_index,
        f"/fixture/object-{object_index}",
        ET_EXEC if object_index == 0 else ET_DYN,
        f"{object_index + 1:064x}",
        len(rows),
        packed,
        hashlib.sha256(_ROW_DIGEST_DOMAIN + packed).hexdigest(),
    )


def _source(
    monkeypatch: pytest.MonkeyPatch,
    *,
    absent: bool = False,
) -> PartitionedReachabilityContract:
    snapshots = (
        _snapshot(0, (
            (0x400000, b"\xc3", "ret"),
            (0x400010, b"\xff\xd0", "call_indirect"),
            (0x400020, b"\xff\x25\x10\0\0\0", "jump_indirect"),
        )),
        _snapshot(1, (
            (0x700000, b"\xff\x20", "jump_indirect"),
            (0x700010, b"\xc3", "ret"),
        )),
    )
    dispositions = (
        IndirectSiteDisposition(
            ObjectRelativeLocation(0, 0x400010),
            "call_indirect", "missing_family", None,
        ),
        IndirectSiteDisposition(
            ObjectRelativeLocation(0, 0x400020),
            "jump_indirect", "missing_family", None,
        ),
        IndirectSiteDisposition(
            ObjectRelativeLocation(1, 0x700001 if absent else 0x700000),
            "jump_indirect", "missing_family", None,
        ),
    )
    inventory = SimpleNamespace(
        dispositions=dispositions,
        missing_independent_rule_count=3,
    )
    source = object.__new__(PartitionedReachabilityContract)
    values = {
        "_inventory": inventory,
        "_snapshots": snapshots,
        "partitions": (
            SimpleNamespace(missing_independent_rule_count=2),
            SimpleNamespace(missing_independent_rule_count=1),
        ),
        "partition_count": 2,
        "object_partition_complete": True,
        "production_partition_capacity_satisfied": True,
        "non_authoritative": True,
        "complete_decoder_graph": False,
        "contract_sha256": "a" * 64,
        "source_inventory_sha256": "b" * 64,
        "boundary_index_sha256": "c" * 64,
    }
    for name, value in values.items():
        object.__setattr__(source, name, value)
    monkeypatch.setattr(
        PartitionedReachabilityContract,
        "canonical_bytes",
        lambda self, _deadline=None: b"source"
        if self is source
        else (_ for _ in ()).throw(AssertionError()),
    )
    return source


def test_census_classifies_all_exact_gap_operands_with_logarithmic_lookup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _source(monkeypatch)
    calls = 0
    original = census._row_address

    def counted(*args: object, **kwargs: object):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(census, "_row_address", counted)
    result = census.bind_missing_operand_census(source)

    assert result.missing_site_count == 3
    assert result.register_operand_count == 1
    assert result.base_index_memory_operand_count == 1
    assert result.rip_relative_memory_operand_count == 1
    assert result.object_family_counts == ((0, 1, 0, 1), (1, 0, 1, 0))
    assert tuple(row.family for row in result.dispositions) == (
        "register_operand",
        "rip_relative_memory_operand",
        "base_index_memory_operand",
    )
    assert calls <= 10
    assert result.exact_gap_census_complete is True
    assert result.logarithmic_row_lookup is True
    assert result.independent_rules_emitted is False
    assert result.post_root_slot_immutability_bound is False
    assert result.complete_decoder_graph is False
    assert result.verifier_authority is False
    result.canonical_bytes()
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(result)


def test_census_additively_propagates_post_root_immutability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _source(monkeypatch)
    object.__setattr__(source, "post_root_slot_immutability_bound", True)

    result = census.bind_missing_operand_census(source)

    assert result.schema_version == census.ORDINARY_PLT_SCHEMA_VERSION
    assert result.backend == census.ORDINARY_PLT_BACKEND
    assert result.post_root_slot_immutability_bound is True
    assert result.independent_rules_emitted is False
    assert result.independent_indirect_rules_complete is False
    assert result.complete_decoder_graph is False
    assert result.verifier_authority is False


def test_census_additively_propagates_resolver_rule_lineage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _source(monkeypatch)
    prior = source._inventory
    inventory = object.__new__(MissingRipResolverRuleReachabilityInventory)
    object.__setattr__(inventory, "dispositions", prior.dispositions)
    object.__setattr__(
        inventory,
        "missing_independent_rule_count",
        prior.missing_independent_rule_count,
    )
    object.__setattr__(source, "_inventory", inventory)
    object.__setattr__(source, "post_root_slot_immutability_bound", True)
    object.__setattr__(source, "resolver_causality_bound", True)
    object.__setattr__(source, "every_resolver_rule_retained", True)
    object.__setattr__(source, "target_inference_performed", False)

    result = census.bind_missing_operand_census(source)

    assert result.schema_version == census.RESOLVER_RULE_SCHEMA_VERSION
    assert result.backend == census.RESOLVER_RULE_BACKEND
    assert result.post_root_slot_immutability_bound is True
    assert result.resolver_causality_bound is True
    assert result.every_resolver_rule_retained is True
    assert result.target_inference_performed is False
    assert result.independent_rules_emitted is False
    assert result.missing_site_count == 3
    canonical = result.canonical_bytes()
    assert b'"resolver_causality_bound":true' in canonical

    object.__setattr__(result, "every_resolver_rule_retained", False)
    with pytest.raises(census.MissingOperandCensusError, match="stale or forged"):
        result.canonical_bytes()


def test_census_rejects_absent_rows_wrong_sources_and_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(TypeError, match="exact G6I7"):
        census.bind_missing_operand_census(object())  # type: ignore[arg-type]

    with pytest.raises(census.MissingOperandCensusError, match="absent"):
        census.bind_missing_operand_census(_source(monkeypatch, absent=True))

    source = _source(monkeypatch)
    result = census.bind_missing_operand_census(source)
    object.__setattr__(result, "register_operand_count", 2)
    with pytest.raises(census.MissingOperandCensusError, match="stale or forged"):
        result.canonical_bytes()


def test_census_is_builder_minted() -> None:
    with pytest.raises(TypeError, match="builder-minted"):
        census.MissingOperandCensus(object(), object(), ())  # type: ignore[arg-type]
