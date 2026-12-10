"""Hostile tests for ordinary-PLT page-protection planning."""

from __future__ import annotations

import pickle

import pytest

from src.verification import forward_edge_ordinary_plt_slot_protection as binder
from src.verification import forward_edge_ordinary_plt_slot_census as census_binder
from src.verification import forward_edge_dynamic_plt_slot_trace as trace_binder
from src.verification.forward_edge_live_decoder import ObjectRelativeLocation
from src.verification.forward_edge_runtime_object_bijection import RuntimeObjectMap
from test_forward_edge_dynamic_plt_slot_trace import _matching_inventory
from test_forward_edge_ordinary_plt_slot_census import _fixture


def test_complete_writable_inventory_becomes_minimal_read_only_page_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inventory, _census = _matching_inventory(monkeypatch)

    plan = binder.plan_ordinary_plt_slot_protection(inventory)

    assert plan._source is inventory
    assert plan.slot_count == 1
    assert plan.page_count == 1
    assert plan.mprotect_call_count == 1
    assert plan.page_size == 4096
    page = plan.pages[0]
    assert (page.start, page.end) == (0x102000, 0x103000)
    assert (page.mapping_start, page.mapping_end) == (0x102000, 0x103000)
    assert page.mapping_permissions == "rw-p"
    assert page.slots[0].runtime_address == 0x102000
    assert page.slots[0].expected_value == 0x203000
    span = plan.spans[0]
    assert (span.start, span.end, span.page_count) == (
        0x102000,
        0x103000,
        1,
    )
    assert span.protection == "r--p"
    assert plan.every_eligible_slot_covered is True
    assert plan.coalesced_mprotect_spans_bound is True
    assert plan.pre_protection_slot_revalidation_required is True
    assert plan.post_protection_map_revalidation_required is True
    assert plan.post_protection_slot_revalidation_required is True
    assert plan.root_state_restoration_required is True
    assert plan.kill_all_filter_required_after_protection is True
    assert plan.live_page_protection_observed is False
    assert plan.post_root_slot_immutability_bound is False
    assert plan.independent_indirect_rules_complete is False
    assert plan.confinement_bound is False
    assert plan.verifier_authority is False
    assert plan.non_authoritative is True
    assert plan.canonical_bytes() == plan._state


def test_read_only_or_causality_blocked_inventory_cannot_form_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, _held, _observed, root = _fixture(monkeypatch)
    object.__setattr__(root, "maps", (RuntimeObjectMap(
        0x102000,
        0x103000,
        "r--p",
        0x2000,
        "00:01",
        1,
    ),))
    census = census_binder.census_ordinary_plt_slots(source)
    inventory = trace_binder.bind_dynamic_plt_slot_plans(census)

    with pytest.raises(
        binder.OrdinaryPltSlotProtectionError,
        match="cover every slot",
    ):
        binder.plan_ordinary_plt_slot_protection(inventory)


def test_page_rejects_cross_page_slot_or_inexact_mapping() -> None:
    word = binder.ProtectedSlotWord(
        0x102FFF,
        0x203000,
        "bb0f0124ace0fe3f0ae82a64c03ad8bdc04dafd709d185b40024fec067ad5328",
        ObjectRelativeLocation(0, 0x1000),
        "a" * 64,
    )
    with pytest.raises(ValueError, match="page is malformed"):
        binder.SlotProtectionPage(
            0x102000,
            0x103000,
            0x102000,
            0x103000,
            "rw-p",
            (word,),
        )

    aligned = binder.ProtectedSlotWord(
        0x102000,
        0x203000,
        "bb0f0124ace0fe3f0ae82a64c03ad8bdc04dafd709d185b40024fec067ad5328",
        ObjectRelativeLocation(0, 0x1000),
        "a" * 64,
    )
    with pytest.raises(ValueError, match="page is malformed"):
        binder.SlotProtectionPage(
            0x102000,
            0x103000,
            0x102800,
            0x103000,
            "rw-p",
            (aligned,),
        )


def test_span_requires_exact_page_geometry_and_read_only_destination() -> None:
    with pytest.raises(ValueError, match="span is malformed"):
        binder.SlotProtectionSpan(
            0x102000,
            0x104000,
            0x102000,
            0x104000,
            1,
            "r--p",
        )
    with pytest.raises(ValueError, match="span is malformed"):
        binder.SlotProtectionSpan(
            0x102000,
            0x103000,
            0x102000,
            0x103000,
            1,
            "rw-p",
        )


def test_coalescing_merges_adjacent_pages_only_inside_one_mapping() -> None:
    words = tuple(
        binder.ProtectedSlotWord(
            address,
            0x203000,
            "bb0f0124ace0fe3f0ae82a64c03ad8bdc04dafd709d185b40024fec067ad5328",
            ObjectRelativeLocation(0, 0x1000 + ordinal),
            f"{ordinal + 1:064x}",
        )
        for ordinal, address in enumerate((0x102000, 0x103000, 0x104000))
    )
    pages = (
        binder.SlotProtectionPage(
            0x102000, 0x103000, 0x102000, 0x104000, "rw-p", (words[0],)
        ),
        binder.SlotProtectionPage(
            0x103000, 0x104000, 0x102000, 0x104000, "rw-p", (words[1],)
        ),
        binder.SlotProtectionPage(
            0x104000, 0x105000, 0x104000, 0x105000, "rw-p", (words[2],)
        ),
    )

    spans = binder._coalesce_pages(pages)

    assert tuple((span.start, span.end, span.page_count) for span in spans) == (
        (0x102000, 0x104000, 2),
        (0x104000, 0x105000, 1),
    )


def test_plan_mutation_forgery_and_serialization_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inventory, _census = _matching_inventory(monkeypatch)
    plan = binder.plan_ordinary_plt_slot_protection(inventory)

    with pytest.raises(TypeError, match="exact dynamic PLT"):
        binder.plan_ordinary_plt_slot_protection(object())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="builder-minted"):
        binder.OrdinaryPltSlotProtectionPlan(  # type: ignore[arg-type]
            object(),
            inventory,
            inventory.digest(),
            inventory.canonical_bytes(),
            plan.pages,
            plan.spans,
        )
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(plan)
    object.__setattr__(plan, "plan_sha256", "0" * 64)
    with pytest.raises(
        binder.OrdinaryPltSlotProtectionError,
        match="stale or forged",
    ):
        plan.canonical_bytes()
