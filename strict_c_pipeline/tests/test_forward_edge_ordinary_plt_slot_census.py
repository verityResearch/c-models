"""Adversarial tests for the ordinary eager-PLT slot census."""

from __future__ import annotations

import hashlib
import pickle
from types import SimpleNamespace

import pytest

from src.verification import forward_edge_ordinary_plt_slot_census as binder
from src.verification.forward_edge_control_relocations import (
    HeldRelocationDisposition,
)
from src.verification.forward_edge_eager_plt_candidates import (
    EagerPltCandidate,
    EagerPltCandidateInventory,
)
from src.verification.forward_edge_live_decoder import ObjectRelativeLocation
from src.verification.forward_edge_runtime_object_bijection import RuntimeObjectMap
from src.verification.forward_edge_runtime_relocations import RuntimeRelocationWord
from src.verification.forward_edge_runtime_resolver_candidates import (
    RuntimeResolverCandidateInventory,
)
from src.verification.forward_edge_startup_relocations import ResolvedSymbol


SOURCE_DIGEST = "a" * 64
RELOCATION_DIGEST = "b" * 64
DEFINITION_DIGEST = "c" * 64
VALUE_DIGEST = hashlib.sha256((0x203000).to_bytes(8, "little")).hexdigest()
WINDOW = bytes(range(16))
WINDOW_DIGEST = hashlib.sha256(WINDOW).hexdigest()


class _Rows:
    def row_at(self, address: int):
        if address == 0x1000:
            return SimpleNamespace(
                virtual_address=address,
                file_offset=address,
                byte_length=6,
                raw_bytes=b"\xff\x25\xfa\x0f\x00\x00",
                terminator="jump_indirect",
            )
        if address == 0x3000:
            return SimpleNamespace(
                virtual_address=address,
                file_offset=address,
                byte_length=1,
                raw_bytes=b"\x90",
                terminator="trap",
            )
        return None


def _fixture(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(binder, "EXPECTED_SOURCE_CANDIDATE_COUNT", 1)
    monkeypatch.setattr(
        EagerPltCandidateInventory,
        "digest",
        lambda self, _deadline=None: binder.G6F_INVENTORY_SHA256,
    )
    monkeypatch.setattr(
        RuntimeResolverCandidateInventory,
        "canonical_bytes",
        lambda self, _deadline=None: b"g6h-source",
    )

    site = ObjectRelativeLocation(0, 0x1000)
    target = ObjectRelativeLocation(1, 0x3000)
    symbol = ResolvedSymbol(
        0,
        7,
        "ordinary_target",
        "GLIBC_2.2.5",
        0x9691A75,
        False,
        1,
        9,
        target.virtual_address,
        DEFINITION_DIGEST,
    )
    candidate = EagerPltCandidate(
        site,
        "jump_indirect",
        0x2000,
        target,
        RELOCATION_DIGEST,
        symbol,
    )
    held = HeldRelocationDisposition(
        object_index=0,
        destination=0x2000,
        kind=7,
        record_file_offset=0x80,
        width=8,
        encoding="rela",
        source_table="jmprel",
        symbol_index=7,
        addend=0,
        record_sha256="d" * 64,
        relocation_sha256=RELOCATION_DIGEST,
        relr_bit_index=None,
        symbol_name="ordinary_target",
        symbol_kind=2,
        symbol_bind=1,
        symbol_version_name="GLIBC_2.2.5",
        object_bind_now=False,
        in_declared_gnu_relro=True,
        control_class="jump_slot",
        disposition="object_lazy_declared_relro",
    )
    held_bytes = (bytes(0x4000), bytes(0x3000) + WINDOW + bytes(0x1000))
    root = SimpleNamespace(
        maps=(RuntimeObjectMap(
            0x102000,
            0x103000,
            "r--p",
            0x2000,
            "00:01",
            1,
        ),),
        snapshot_only=True,
    )
    observed = RuntimeRelocationWord(
        object_index=0,
        destination=0x2000,
        runtime_address=0x102000,
        width=8,
        relocation_sha256=RELOCATION_DIGEST,
        control_class="jump_slot",
        symbol_kind=2,
        runtime_value=0x203000,
        value_sha256=VALUE_DIGEST,
        control_target_required=True,
        target_object_index=1,
        target_virtual_address=0x3000,
        target_file_offset=0x3000,
        target_window_size=16,
        target_window_sha256=WINDOW_DIGEST,
    )
    g6f = object.__new__(EagerPltCandidateInventory)
    object.__setattr__(g6f, "candidates", (candidate,))
    object.__setattr__(g6f, "_source", SimpleNamespace(
        _relocations=SimpleNamespace(relocations=(held,)),
        _index=SimpleNamespace(object_indexes=(_Rows(), _Rows())),
    ))
    runtime = SimpleNamespace(
        _inputs=SimpleNamespace(runtime_seal=root, held_bytes=held_bytes),
        root_observations_equal=True,
        runtime_state_bound=True,
        runtime_control_targets_bound=True,
        relocations=(observed,),
        load_biases=((0, 0x100000), (1, 0x200000)),
    )
    source = object.__new__(RuntimeResolverCandidateInventory)
    object.__setattr__(source, "_source", g6f)
    object.__setattr__(source, "_runtime", runtime)
    object.__setattr__(source, "_root_seal", root)
    object.__setattr__(source, "runtime_relocation_state_sha256", "e" * 64)
    object.__setattr__(source, "runtime_object_seal_sha256", "f" * 64)
    object.__setattr__(source, "runtime_environment_seal_sha256", "1" * 64)
    object.__setattr__(source, "boundary_index_sha256", "2" * 64)
    return source, held, observed, root


def test_census_records_one_matching_read_only_slot_without_rule_authority(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, _held, _observed, _root = _fixture(monkeypatch)

    result = binder.census_ordinary_plt_slots(source)

    assert result.read_only_matching_slot_count == 1
    assert result.evidence[0].slot_map_permissions == "r--p"
    assert result.evidence[0].outcome == "bound_read_only"
    assert result.held_strong_ordinary_resolution_retained is True
    assert result.root_slot_values_censused is True
    assert result.slot_mapping_permissions_censused is True
    assert result.source_candidate_count == 1
    assert result.writable_slot_count == 0
    assert result.runtime_target_mismatch_count == 0
    assert result.post_root_slot_immutability_bound is False
    assert result.independent_indirect_rules_complete is False
    assert result.complete_decoder_graph is False
    assert result.verifier_authority is False
    assert result.non_authoritative is True
    assert result.canonical_bytes() == result._wire


def test_runtime_target_mismatch_remains_an_explicit_gap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, _held, observed, _root = _fixture(monkeypatch)
    object.__setattr__(observed, "target_object_index", 0)
    object.__setattr__(observed, "target_virtual_address", 0x3000)
    object.__setattr__(observed, "runtime_value", 0x103000)
    object.__setattr__(observed, "target_file_offset", 0x3000)
    object.__setattr__(
        observed,
        "target_window_sha256",
        hashlib.sha256(bytes(16)).hexdigest(),
    )

    result = binder.census_ordinary_plt_slots(source)

    assert result.read_only_matching_slot_count == 0
    assert result.runtime_target_mismatch_count == 1
    assert result.evidence[0].outcome == "runtime_target_mismatch"


def test_writable_slot_remains_an_explicit_gap_without_a_rule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, _held, _observed, root = _fixture(monkeypatch)
    object.__setattr__(root, "maps", (RuntimeObjectMap(
        0x102000,
        0x103000,
        "rw-p",
        0x2000,
        "00:01",
        1,
    ),))

    result = binder.census_ordinary_plt_slots(source)

    assert result.source_candidate_count == 1
    assert result.read_only_matching_slot_count == 0
    assert result.writable_slot_count == 1
    assert result.evidence[0].outcome == "writable_slot"


def test_held_relocation_must_be_strong_ordinary_jump_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, held, _observed, _root = _fixture(monkeypatch)
    object.__setattr__(held, "kind", 6)

    with pytest.raises(
        binder.OrdinaryPltSlotCensusError,
        match="held relocation",
    ):
        binder.census_ordinary_plt_slots(source)


def test_census_rejects_nested_evidence_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, _held, _observed, _root = _fixture(monkeypatch)
    result = binder.census_ordinary_plt_slots(source)
    object.__setattr__(result.evidence[0], "runtime_value", 1)

    with pytest.raises(
        binder.OrdinaryPltSlotCensusError,
        match="stale or forged",
    ):
        result.canonical_bytes()


def test_public_types_deadlines_and_serialization_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, _held, _observed, _root = _fixture(monkeypatch)
    result = binder.census_ordinary_plt_slots(source)

    with pytest.raises(TypeError, match="exact G6H"):
        binder.census_ordinary_plt_slots(object())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="finite"):
        binder.census_ordinary_plt_slots(  # type: ignore[arg-type]
            object(), deadline_monotonic=float("nan")
        )
    with pytest.raises(binder.OrdinaryPltSlotCensusError, match="expired"):
        binder.census_ordinary_plt_slots(  # type: ignore[arg-type]
            object(), deadline_monotonic=0.0
        )
    with pytest.raises(TypeError, match="builder-minted"):
        binder.OrdinaryPltSlotCensus(  # type: ignore[call-arg]
            object(), object(), SOURCE_DIGEST, (), "3" * 64
        )
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(result)
