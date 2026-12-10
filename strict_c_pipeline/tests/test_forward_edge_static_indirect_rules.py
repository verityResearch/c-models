"""Adversarial tests for G6E static RIP-relative rule binding."""

from __future__ import annotations

import copy
import pickle
import struct
from types import SimpleNamespace

import pytest

from src.verification import forward_edge_static_indirect_rules as binder
from src.verification.forward_edge_control_relocations import (
    HeldRelocationDisposition,
    inventory_control_relocations,
)
from src.verification.forward_edge_live_decoder import IndirectSiteRule
from src.verification.forward_edge_startup_relocations import (
    ResolvedSymbol,
    resolve_startup_relocations,
)


def _packed_row(address: int, raw: bytes, terminator: str) -> bytes:
    kind = binder._TERMINATORS.index(terminator)
    return binder._ROW.pack(
        address, address, len(raw), kind, 0, raw.ljust(15, b"\0")
    )


def _fake_index(*rows: tuple[int, bytes, str]) -> SimpleNamespace:
    packed = b"".join(_packed_row(*row) for row in sorted(rows))
    snapshot = SimpleNamespace(
        object_index=0,
        row_count=len(rows),
        packed_rows=packed,
    )
    item = SimpleNamespace(require_packed_snapshot=lambda _deadline: snapshot)
    return SimpleNamespace(object_indexes=(item,), _startup=object())


def _relocation(*, bind_now: bool = True, symbol_kind: int = 2):
    return HeldRelocationDisposition(
        object_index=0,
        destination=0x2000,
        kind=7,
        record_file_offset=0x300,
        width=8,
        encoding="rela",
        source_table="jmprel",
        symbol_index=7,
        addend=0,
        record_sha256="1" * 64,
        relocation_sha256="2" * 64,
        relr_bit_index=None,
        symbol_name="target",
        symbol_kind=symbol_kind,
        symbol_bind=1,
        symbol_version_name=None,
        object_bind_now=bind_now,
        in_declared_gnu_relro=True,
        control_class="jump_slot",
        disposition=(
            "object_eager_declared_relro"
            if bind_now
            else "object_lazy_declared_relro"
        ),
    )


def _rip_call(site: int, slot: int) -> bytes:
    displacement = slot - (site + 6)
    return b"\xff\x15" + displacement.to_bytes(4, "little", signed=True)


def test_whole_scan_binds_only_exact_eager_ordinary_rip_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    site = 0x1009
    index = _fake_index(
        (0x1000, b"\xff\xd0", "call_indirect"),
        (0x1002, b"\xff\x14\x25\x00\x00\x00\x00", "call_indirect"),
        (site, _rip_call(site, 0x2000), "call_indirect"),
        (0x1100, b"\x90", "none"),
    )
    relocations = SimpleNamespace(relocations=(_relocation(),))
    resolved = ResolvedSymbol(
        0, 7, "target", None, None, False, 0, 9, 0x1100, "3" * 64
    )
    observed: list[tuple[object, object]] = []

    def resolve(_source: object, references: object, **kwargs: object):
        observed.append((references, kwargs.get("deadline_monotonic")))
        return (resolved,)

    monkeypatch.setattr(binder, "resolve_ordinary_function_symbols", resolve)
    policy = binder.load_static_indirect_rule_policy()
    dispositions, candidates, symbols = binder._scan(
        index, relocations, policy, None  # type: ignore[arg-type]
    )

    assert observed == [(((0, 7),), None)]
    assert symbols == (resolved,)
    assert [item.outcome for item in dispositions] == [
        "register_operand",
        "base_index_memory_operand",
        "bound_ordinary_relocation",
    ]
    assert len(candidates) == 1
    assert candidates[0].site.virtual_address == site
    assert candidates[0].target.virtual_address == 0x1100
    assert candidates[0].policy_sha256 == binder.POLICY_SHA256
    assert not isinstance(candidates[0], IndirectSiteRule)
    assert not hasattr(candidates[0], "authority_pin_sha256")
    assert not hasattr(policy, "authority_kind")


@pytest.mark.parametrize(
    ("relocation", "outcome"),
    [
        (_relocation(bind_now=False), "lazy_jump_slot"),
        (_relocation(symbol_kind=10), "relocation_symbol_not_ordinary_function"),
        (None, "rip_slot_without_relocation"),
    ],
)
def test_lazy_ifunc_and_unmatched_rip_slots_do_not_resolve(
    relocation: HeldRelocationDisposition | None,
    outcome: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    site = 0x1000
    index = _fake_index((site, _rip_call(site, 0x2000), "call_indirect"))
    relocations = SimpleNamespace(
        relocations=() if relocation is None else (relocation,)
    )
    monkeypatch.setattr(
        binder,
        "resolve_ordinary_function_symbols",
        lambda *_args: (_ for _ in ()).throw(AssertionError("must not resolve")),
    )
    dispositions, candidates, symbols = binder._scan(
        index,
        relocations,  # type: ignore[arg-type]
        binder.load_static_indirect_rule_policy(),
        None,
    )
    assert [item.outcome for item in dispositions] == [outcome]
    assert candidates == ()
    assert symbols == ()


def test_exact_operand_disagreement_and_slot_overflow_fail_closed() -> None:
    policy = binder.load_static_indirect_rule_policy()
    relocations = SimpleNamespace(relocations=())
    notrack = _fake_index(
        (0x1000, b"\x3e\xff\x15\x00\x00\x00\x00", "call_indirect")
    )
    with pytest.raises(binder.StaticIndirectRuleError, match="exact operand"):
        binder._scan(notrack, relocations, policy, None)  # type: ignore[arg-type]

    # Change displacement to +1 so next RIP plus displacement crosses uint64.
    max_site = (1 << 64) - 6
    raw = b"\xff\x15\x01\x00\x00\x00"
    overflow = _fake_index((max_site, raw, "call_indirect"))
    with pytest.raises(binder.StaticIndirectRuleError, match="overflows uint64"):
        binder._scan(overflow, relocations, policy, None)  # type: ignore[arg-type]


def test_policy_is_descriptor_bound_copy_closed_and_unserializable() -> None:
    policy = binder.load_static_indirect_rule_policy()
    policy.validate()
    with pytest.raises(TypeError, match="cannot be serialized"):
        copy.copy(policy)
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(policy)


def test_real_empty_private_index_binds_lineage_and_partial_flags(tmp_path) -> None:
    streaming_tests = pytest.importorskip("test_forward_edge_streaming_index")
    _source, index = streaming_tests._private_closure_index(tmp_path)
    relocations = inventory_control_relocations(index._startup)
    result = binder.bind_static_indirect_rules(
        index,
        relocations,
        binder.load_static_indirect_rule_policy(),
    )

    assert result.indirect_site_count == 0
    assert result.bound_candidate_count == 0
    assert result.candidates == ()
    assert result.whole_index_scanned is True
    assert result.supported_policy_family_scan_complete is True
    assert result.independent_indirect_rules_complete is False
    assert result.runtime_slot_values_bound is False
    assert result.verifier_authority is False
    assert result.rollout_authority is False
    assert result.non_authoritative is True
    assert len(result.digest()) == 64
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(result)


def test_public_binder_rejects_equal_value_distinct_d8i1_source(tmp_path) -> None:
    streaming_tests = pytest.importorskip("test_forward_edge_streaming_index")
    startup_tests = pytest.importorskip("test_forward_edge_startup_relocations")
    _source, index = streaming_tests._private_closure_index(tmp_path)
    distinct = resolve_startup_relocations(startup_tests._pinned_startup())
    relocations = inventory_control_relocations(distinct)
    with pytest.raises(binder.StaticIndirectRuleError, match="do not share exact"):
        binder.bind_static_indirect_rules(
            index,
            relocations,
            binder.load_static_indirect_rule_policy(),
        )


def test_public_constructor_types_and_deadline_fail_closed() -> None:
    with pytest.raises(TypeError, match="binder-minted"):
        binder.StaticIndirectRuleInventory(  # type: ignore[call-arg]
            object(), object(), object(), object(), (), (), (), None
        )
    with pytest.raises(ValueError, match="finite"):
        binder.bind_static_indirect_rules(  # type: ignore[arg-type]
            object(), object(), object(), deadline_monotonic=float("nan")
        )
    with pytest.raises(binder.StaticIndirectRuleError, match="expired"):
        binder.bind_static_indirect_rules(  # type: ignore[arg-type]
            object(), object(), object(), deadline_monotonic=0.0
        )


def test_canonical_encoder_checks_deadline_during_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def monotonic() -> float:
        nonlocal calls
        calls += 1
        return 0.0 if calls == 1 else 2.0

    monkeypatch.setattr(binder.time, "monotonic", monotonic)
    with pytest.raises(binder.StaticIndirectRuleError, match="expired"):
        binder._canonical_bytes(list(range(2_000)), 1.0)
    assert calls >= 2
