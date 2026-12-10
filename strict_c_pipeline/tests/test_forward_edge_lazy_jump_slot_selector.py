"""Hostile contracts for the G6I10R lazy JUMP_SLOT selector."""

from __future__ import annotations

import pickle
from pathlib import Path

import pytest

from src.verification import forward_edge_lazy_jump_slot_selector as selector
from src.verification.forward_edge_live_decoder import ObjectRelativeLocation


EXPECTED = (
    (0x4062F4, 0x54A000),
    (0x406344, 0x54A028),
    (0x406354, 0x54A030),
    (0x4063B4, 0x54A060),
    (0x406404, 0x54A088),
    (0x406414, 0x54A090),
    (0x406444, 0x54A0A8),
    (0x406474, 0x54A0C0),
    (0x406494, 0x54A0D0),
    (0x406514, 0x54A110),
)


def _set(owner: object, **values: object) -> None:
    for name, value in values.items():
        object.__setattr__(owner, name, value)


def test_selector_is_exact_descriptor_held_and_aslr_free() -> None:
    policy = selector.load_lazy_jump_slot_selector()
    assert policy.policy_sha256 == selector.POLICY_SHA256
    assert policy.backend == selector.BACKEND
    assert policy.page_start == selector.EXPECTED_PAGE_START == 0x54A000
    assert policy.page_end == selector.EXPECTED_PAGE_END == 0x54B000
    assert len(policy.selectors) == selector.EXPECTED_SLOT_COUNT == 10
    assert tuple(
        (row.site.virtual_address, row.slot_virtual_address)
        for row in policy.selectors
    ) == EXPECTED
    assert all(row.site.object_index == 0 for row in policy.selectors)
    assert all(not hasattr(row, "runtime_address") for row in policy.selectors)
    assert len({
        row.relocation_sha256 for row in policy.selectors
    }) == selector.EXPECTED_SLOT_COUNT
    with pytest.raises(TypeError, match="loader-minted"):
        selector.LazyJumpSlotSelectorPolicy(  # type: ignore[arg-type]
            object(), b"{}", (), ()
        )
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(policy)


def test_selector_rejects_symlink_hardlink_replacement_and_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = selector._POLICY_PATH.read_bytes()
    original = tmp_path / "selector.json"
    original.write_bytes(raw)
    monkeypatch.setattr(selector, "_POLICY_PATH", original)
    policy = selector.load_lazy_jump_slot_selector()

    replacement = tmp_path / "replacement.json"
    replacement.write_bytes(raw)
    original.unlink()
    replacement.rename(original)
    with pytest.raises(
        selector.LazyJumpSlotSelectorError,
        match="stale or replaced",
    ):
        policy.canonical_bytes()

    symlink = tmp_path / "selector-link.json"
    symlink.symlink_to(original)
    monkeypatch.setattr(selector, "_POLICY_PATH", symlink)
    with pytest.raises(
        selector.LazyJumpSlotSelectorError,
        match="opened safely",
    ):
        selector.load_lazy_jump_slot_selector()

    hardlink = tmp_path / "selector-hard.json"
    hardlink.hardlink_to(original)
    monkeypatch.setattr(selector, "_POLICY_PATH", hardlink)
    with pytest.raises(
        selector.LazyJumpSlotSelectorError,
        match="bounded regular file",
    ):
        selector.load_lazy_jump_slot_selector()

    hardlink.unlink()
    original.write_bytes(raw[:-2] + b"x\n")
    monkeypatch.setattr(selector, "_POLICY_PATH", original)
    with pytest.raises(
        selector.LazyJumpSlotSelectorError,
        match="digest differs",
    ):
        selector.load_lazy_jump_slot_selector()


def test_selector_rows_fail_closed_outside_exact_page_or_type() -> None:
    row = selector.load_lazy_jump_slot_selector().selectors[0]
    for changed in (
        selector.LazyJumpSlotSelector(
            ObjectRelativeLocation(1, row.site.virtual_address),
            row.slot_virtual_address,
            row.relocation_sha256,
        ),
        selector.LazyJumpSlotSelector(
            row.site,
            selector.EXPECTED_PAGE_END,
            row.relocation_sha256,
        ),
        selector.LazyJumpSlotSelector(
            row.site,
            row.slot_virtual_address + 1,
            row.relocation_sha256,
        ),
        selector.LazyJumpSlotSelector(
            row.site,
            row.slot_virtual_address,
            "x" * 64,
        ),
    ):
        with pytest.raises(selector.LazyJumpSlotSelectorError):
            changed.canonical_payload()

    forged = selector.LazyJumpSlotSelector(
        row.site,
        row.slot_virtual_address,
        row.relocation_sha256,
    )
    _set(forged, site=(0, row.site.virtual_address))
    with pytest.raises(
        selector.LazyJumpSlotSelectorError,
        match="wrong exact type",
    ):
        forged.canonical_payload()


def test_policy_mint_detects_field_and_tuple_splices() -> None:
    policy = selector.load_lazy_jump_slot_selector()
    assert policy._fast_validate()
    first = policy.selectors[0]
    changed = selector.LazyJumpSlotSelector(
        first.site,
        first.slot_virtual_address,
        "0" * 64,
    )
    _set(policy, selectors=(changed, *policy.selectors[1:]))
    assert not policy._fast_validate()

    policy = selector.load_lazy_jump_slot_selector()
    _set(policy, page_end=policy.page_end + 0x1000)
    assert not policy._fast_validate()
