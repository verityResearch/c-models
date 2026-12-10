"""Contracts for the G6I10R lazy JUMP_SLOT monitor plan."""

from __future__ import annotations

import hashlib
import pickle
from types import SimpleNamespace

import pytest

from src.verification import forward_edge_lazy_jump_slot_rule as lazy
from src.verification import forward_edge_lazy_jump_slot_selector as selector
from src.verification.forward_edge_control_relocations import (
    HeldRelocationDisposition,
)
from src.verification.forward_edge_live_decoder import ObjectRelativeLocation
from src.verification.forward_edge_nonzero_addend_rip_slot_plan import (
    NonzeroAddendRipSlotDisposition,
    NonzeroAddendRipSlotMonitorPlan,
    RELOCATION_PRESENT_UNSUPPORTED,
)
from src.verification.forward_edge_ordinary_plt_slot_protection import (
    OrdinaryPltSlotProtectionPlan,
)
from src.verification.forward_edge_runtime_object_bijection import (
    RuntimeHeldObject,
    RuntimeObjectMap,
    RuntimeObjectSeal,
)
from src.verification.forward_edge_runtime_relocations import (
    RuntimeRelocationState,
    RuntimeRelocationWord,
)
from src.verification.forward_edge_runtime_resolver_candidates import (
    RuntimeResolverCandidateInventory,
)


def _set(owner: object, **values: object) -> None:
    for name, value in values.items():
        object.__setattr__(owner, name, value)


def _fake_sources(monkeypatch: pytest.MonkeyPatch):
    policy = selector.load_lazy_jump_slot_selector()
    source_map = RuntimeObjectMap(
        0x54A000, 0x54B000, "rw-p", 0, "00:01", 7, "/fixture"
    )
    target_map = RuntimeObjectMap(
        0x700000, 0x710000, "r-xp", 0, "00:02", 8, "/libc.so.6"
    )
    source = RuntimeHeldObject(
        0, "/fixture", "1" * 64, 0x600000, "00:01", 7, 10
    )
    target = RuntimeHeldObject(
        3, "/libc.so.6", "2" * 64, 0x200000, "00:02", 8, 11
    )
    root = object.__new__(RuntimeObjectSeal)
    _set(
        root,
        maps=(source_map, target_map),
        held_objects=(source, target),
    )
    monkeypatch.setattr(
        RuntimeObjectSeal,
        "canonical_bytes",
        lambda self: b"root",
    )

    relocation_rows = []
    runtime_rows = []
    dispositions = []
    for ordinal, selected in enumerate(policy.selectors):
        record = object.__new__(HeldRelocationDisposition)
        _set(
            record,
            object_index=0,
            destination=selected.slot_virtual_address,
            relocation_sha256=selected.relocation_sha256,
            record_sha256=f"{ordinal + 1:064x}",
            kind=7,
            width=8,
            encoding="rela",
            source_table="jmprel",
            addend=0,
            symbol_index=ordinal + 1,
            symbol_kind=2,
            control_class="jump_slot",
            disposition="object_lazy_writable",
            in_declared_gnu_relro=False,
            object_bind_now=False,
        )
        relocation_rows.append(record)
        target_virtual_address = 0x1000 + ordinal * 0x10
        value = 0x700000 + target_virtual_address
        runtime = object.__new__(RuntimeRelocationWord)
        _set(
            runtime,
            object_index=0,
            destination=selected.slot_virtual_address,
            runtime_address=selected.slot_virtual_address,
            width=8,
            relocation_sha256=selected.relocation_sha256,
            control_class="jump_slot",
            symbol_kind=2,
            runtime_value=value,
            value_sha256=hashlib.sha256(
                value.to_bytes(8, "little")
            ).hexdigest(),
            control_target_required=True,
            target_object_index=3,
            target_virtual_address=target_virtual_address,
            target_file_offset=target_virtual_address,
            target_window_size=16,
            target_window_sha256=f"{ordinal + 101:064x}",
        )
        runtime_rows.append(runtime)
        dispositions.append(NonzeroAddendRipSlotDisposition(
            selected.site,
            "jump_indirect",
            selected.slot_virtual_address,
            "retained_registry_absent_unpromoted",
            RELOCATION_PRESENT_UNSUPPORTED,
            1,
            ("retained_registry_absent_unpromoted",),
            False,
            selected.relocation_sha256,
            7,
            0,
            "jump_slot",
            "object_lazy_writable",
        ))

    runtime_state = object.__new__(RuntimeRelocationState)
    _set(
        runtime_state,
        _inputs=SimpleNamespace(
            runtime_seal=root,
            disposition=SimpleNamespace(relocations=tuple(relocation_rows)),
        ),
        relocations=tuple(runtime_rows),
        load_biases=((0, 0), (3, 0x700000)),
    )
    inventory = object.__new__(RuntimeResolverCandidateInventory)
    _set(inventory, _runtime=runtime_state, _root_seal=root)
    monkeypatch.setattr(
        RuntimeResolverCandidateInventory,
        "canonical_bytes",
        lambda self, _deadline=None: b"inventory",
    )
    g6i10m = object.__new__(NonzeroAddendRipSlotMonitorPlan)
    _set(
        g6i10m,
        _inventory=inventory,
        dispositions=tuple(sorted(dispositions)),
        every_unresolved_site_classified=True,
        independent_rules_emitted=False,
        target_inference_performed=False,
        plan_sha256="a" * 64,
    )
    monkeypatch.setattr(
        NonzeroAddendRipSlotMonitorPlan,
        "canonical_bytes",
        lambda self, _deadline=None: b"g6i10m",
    )

    ordinary = object.__new__(OrdinaryPltSlotProtectionPlan)
    _set(
        ordinary,
        _source=SimpleNamespace(
            _source=SimpleNamespace(_source=inventory)
        ),
        pages=(SimpleNamespace(start=0x54A000, end=0x54B000),),
        spans=(SimpleNamespace(
            start=0x54A000,
            end=0x54B000,
            mapping_start=0x54A000,
            mapping_end=0x54B000,
        ),),
        plan_sha256="b" * 64,
        mprotect_call_count=2,
        live_page_protection_observed=False,
        post_root_slot_immutability_bound=False,
    )
    monkeypatch.setattr(
        OrdinaryPltSlotProtectionPlan,
        "canonical_bytes",
        lambda self: b"ordinary",
    )
    return policy, g6i10m, ordinary, runtime_rows


def test_plan_joins_all_ten_current_targets_without_extra_mprotect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy, g6i10m, ordinary, _runtime_rows = _fake_sources(monkeypatch)
    plan = lazy.bind_lazy_jump_slot_monitor_plan(
        policy,
        g6i10m,
        ordinary,
    )
    assert plan._fast_validate()
    assert plan.slot_count == selector.EXPECTED_SLOT_COUNT == 10
    assert plan.existing_mprotect_call_count == 2
    assert plan.extra_mprotect_call_count == 0
    assert {
        word.pre_permissions for word in plan.words
    } == {"rw-p"}
    assert {
        (word.protection_start, word.protection_end)
        for word in plan.words
    } == {(0x54A000, 0x54B000)}
    assert {
        word.target.object_index for word in plan.words
    } == {3}
    assert plan.independent_rules_emitted is False
    assert plan.target_inference_performed is False
    assert plan.verifier_authority is False
    assert plan.canonical_bytes()
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(plan)


def test_live_plan_uses_current_inventory_without_post_run_g6i10m(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy, g6i10m, ordinary, _runtime_rows = _fake_sources(monkeypatch)
    plan = lazy.bind_lazy_jump_slot_live_monitor_plan(
        policy,
        g6i10m._inventory,
        ordinary,
    )
    assert plan._fast_validate()
    assert plan._inventory is g6i10m._inventory
    assert plan._ordinary_plan is ordinary
    assert plan.slot_count == 10
    assert plan.extra_mprotect_call_count == 0
    assert plan.current_runtime_targets_bound is True
    assert plan.terminal_evidence_bound is False
    assert plan.canonical_bytes()
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(plan)


def test_plan_rejects_wrong_relocation_target_and_protection_mapping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy, g6i10m, ordinary, runtime_rows = _fake_sources(monkeypatch)
    _set(runtime_rows[0], target_virtual_address=0xDEAD)
    with pytest.raises(
        lazy.LazyJumpSlotRuleError,
        match="current runtime target differs",
    ):
        lazy.bind_lazy_jump_slot_monitor_plan(policy, g6i10m, ordinary)

    policy, g6i10m, ordinary, _ = _fake_sources(monkeypatch)
    ordinary.spans[0].mapping_end = 0x54A800
    with pytest.raises(
        lazy.LazyJumpSlotRuleError,
        match="existing protection",
    ):
        lazy.bind_lazy_jump_slot_monitor_plan(policy, g6i10m, ordinary)


def test_plan_rejects_source_splice_and_post_mint_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy, g6i10m, ordinary, _ = _fake_sources(monkeypatch)
    plan = lazy.bind_lazy_jump_slot_monitor_plan(
        policy,
        g6i10m,
        ordinary,
    )
    _set(plan, slot_count=9)
    assert not plan._fast_validate()

    policy, g6i10m, ordinary, _ = _fake_sources(monkeypatch)
    alien = object.__new__(RuntimeResolverCandidateInventory)
    _set(ordinary._source._source, _source=alien)
    with pytest.raises(
        lazy.LazyJumpSlotRuleError,
        match="current-root lineage",
    ):
        lazy.bind_lazy_jump_slot_monitor_plan(policy, g6i10m, ordinary)


def test_derivation_deep_validates_each_source_exactly_twice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy, g6i10m, ordinary, _ = _fake_sources(monkeypatch)
    calls = {"policy": 0, "g6i10m": 0, "ordinary": 0}
    original_policy = type(policy).canonical_bytes

    def policy_bytes(self):
        calls["policy"] += 1
        return original_policy(self)

    def g6i10m_bytes(self, _deadline=None):
        calls["g6i10m"] += 1
        return b"g6i10m"

    def ordinary_bytes(self):
        calls["ordinary"] += 1
        return b"ordinary"

    monkeypatch.setattr(type(policy), "canonical_bytes", policy_bytes)
    monkeypatch.setattr(
        NonzeroAddendRipSlotMonitorPlan,
        "canonical_bytes",
        g6i10m_bytes,
    )
    monkeypatch.setattr(
        OrdinaryPltSlotProtectionPlan,
        "canonical_bytes",
        ordinary_bytes,
    )
    plan = lazy.bind_lazy_jump_slot_monitor_plan(
        policy,
        g6i10m,
        ordinary,
    )
    assert plan._fast_validate()
    assert calls == {"policy": 2, "g6i10m": 2, "ordinary": 2}


def test_validated_source_path_preserves_bytes_without_deep_revalidation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy, g6i10m, ordinary, _ = _fake_sources(monkeypatch)
    calls = {"g6i10m": 0, "ordinary": 0}

    def deep_g6i10m(self, _deadline=None):
        calls["g6i10m"] += 1
        return b"g6i10m"

    def deep_ordinary(self):
        calls["ordinary"] += 1
        return b"ordinary"

    monkeypatch.setattr(
        NonzeroAddendRipSlotMonitorPlan,
        "canonical_bytes",
        deep_g6i10m,
    )
    monkeypatch.setattr(
        NonzeroAddendRipSlotMonitorPlan,
        "_state_bytes",
        lambda self: b"g6i10m",
    )
    monkeypatch.setattr(
        NonzeroAddendRipSlotMonitorPlan,
        "_fast_validate",
        lambda self: True,
    )
    monkeypatch.setattr(
        OrdinaryPltSlotProtectionPlan,
        "canonical_bytes",
        deep_ordinary,
    )
    monkeypatch.setattr(
        OrdinaryPltSlotProtectionPlan,
        "_state_bytes",
        lambda self: b"ordinary",
    )
    plan, state = (
        lazy._bind_lazy_jump_slot_monitor_plan_from_validated_sources(
            policy,
            g6i10m,
            ordinary,
            g6i10m_state=b"g6i10m",
            ordinary_protection_state=b"ordinary",
        )
    )
    assert plan._fast_validate()
    assert state == plan._state_bytes()
    assert calls == {"g6i10m": 0, "ordinary": 0}
    with pytest.raises(
        lazy.LazyJumpSlotRuleError,
        match="source bytes differ",
    ):
        lazy._bind_lazy_jump_slot_monitor_plan_from_validated_sources(
            policy,
            g6i10m,
            ordinary,
            g6i10m_state=b"wrong",
            ordinary_protection_state=b"ordinary",
        )


def test_monitor_word_rejects_zero_unaligned_or_nonwritable_state() -> None:
    selected = selector.load_lazy_jump_slot_selector().selectors[0]
    target = ObjectRelativeLocation(3, 0x1000)
    value = 0x701000
    base = dict(
        selector=selected,
        runtime_address=selected.slot_virtual_address,
        expected_value=value,
        expected_value_sha256=hashlib.sha256(
            value.to_bytes(8, "little")
        ).hexdigest(),
        relocation_record_sha256="a" * 64,
        target=target,
        target_file_offset=0x1000,
        target_window_size=16,
        target_window_sha256="b" * 64,
        mapping_start=0x54A000,
        mapping_end=0x54B000,
        pre_permissions="rw-p",
        protection_start=0x54A000,
        protection_end=0x54B000,
    )
    assert lazy.LazyJumpSlotMonitorWord(**base).canonical_payload()
    for changes in (
        {"expected_value": 0},
        {"pre_permissions": "r--p"},
        {"mapping_end": selected.slot_virtual_address + 4},
        {"target": (3, 0x1000)},
    ):
        row = lazy.LazyJumpSlotMonitorWord(**(base | changes))
        with pytest.raises(lazy.LazyJumpSlotRuleError):
            row.canonical_payload()
