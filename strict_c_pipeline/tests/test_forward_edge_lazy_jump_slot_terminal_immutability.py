"""Hostile contracts for G6I10R lazy JUMP_SLOT terminal evidence."""

from __future__ import annotations

import hashlib
import pickle
from types import SimpleNamespace

import pytest

from src.verification import (
    forward_edge_lazy_jump_slot_terminal_immutability as terminal,
)
from src.verification.forward_edge_lazy_jump_slot_rule import (
    LazyJumpSlotLiveMonitorPlan,
    LazyJumpSlotMonitorPlan,
    LazyJumpSlotMonitorWord,
)
from src.verification.forward_edge_lazy_jump_slot_selector import (
    load_lazy_jump_slot_selector,
)
from src.verification.forward_edge_live_decoder import ObjectRelativeLocation
from src.verification.forward_edge_ordinary_plt_slot_immutability import (
    OrdinaryPltSlotImmutabilityEvidence,
    ProtectedSpanObservation,
)


def _set(owner: object, **values: object) -> None:
    for name, value in values.items():
        object.__setattr__(owner, name, value)


def _sources(monkeypatch: pytest.MonkeyPatch):
    policy = load_lazy_jump_slot_selector()
    span_start = policy.page_start
    span_end = policy.page_end
    target_values = tuple(0x700000 + ordinal * 0x100 for ordinal in range(10))
    words = tuple(
        LazyJumpSlotMonitorWord(
            selector,
            selector.slot_virtual_address,
            target_values[ordinal],
            hashlib.sha256(
                target_values[ordinal].to_bytes(8, "little")
            ).hexdigest(),
            hashlib.sha256(f"record-{ordinal}".encode("ascii")).hexdigest(),
            ObjectRelativeLocation(3, 0x1000 + ordinal * 0x100),
            0x2000 + ordinal * 0x100,
            32,
            hashlib.sha256(f"window-{ordinal}".encode("ascii")).hexdigest(),
            span_start,
            span_end,
            "rw-p",
            span_start,
            span_end,
        )
        for ordinal, selector in enumerate(policy.selectors)
    )
    ordinary_plan = SimpleNamespace(
        mprotect_call_count=2,
        spans=(
            SimpleNamespace(
                start=span_start,
                end=span_end,
                mapping_start=span_start,
                mapping_end=span_end,
            ),
        ),
    )
    inventory = object()
    live_plan = object.__new__(LazyJumpSlotLiveMonitorPlan)
    _set(
        live_plan,
        _inventory=inventory,
        _ordinary_plan=ordinary_plan,
        words=words,
        slot_count=10,
        existing_mprotect_call_count=2,
        extra_mprotect_call_count=0,
        plan_sha256="a" * 64,
    )
    planning_plan = object.__new__(LazyJumpSlotMonitorPlan)
    _set(
        planning_plan,
        _g6i10m_plan=SimpleNamespace(_inventory=inventory),
        _ordinary_plan=ordinary_plan,
        words=words,
        slot_count=10,
        existing_mprotect_call_count=2,
        extra_mprotect_call_count=0,
        plan_sha256="d" * 64,
    )
    session = "b" * 64
    span_observation = ProtectedSpanObservation(
        0,
        span_start,
        span_end,
        span_start,
        span_end,
        span_start,
        span_end,
        (span_start + 0x100, span_start + 0x108),
        (0x11111111, 0x22222222),
        0,
        "rw-p",
        "r--p",
    )
    ordinary = object.__new__(OrdinaryPltSlotImmutabilityEvidence)
    _set(
        ordinary,
        _plan=ordinary_plan,
        observations=(span_observation,),
        session_sha256=session,
        result_sha256="c" * 64,
        root_state_restored=True,
        kill_all_filter_installed_last=True,
        post_root_slot_immutability_bound=True,
    )
    monkeypatch.setattr(
        LazyJumpSlotLiveMonitorPlan,
        "canonical_bytes",
        lambda self: b"lazy-live-plan",
    )
    monkeypatch.setattr(
        LazyJumpSlotMonitorPlan,
        "canonical_bytes",
        lambda self: b"lazy-planning-plan",
    )
    monkeypatch.setattr(
        OrdinaryPltSlotImmutabilityEvidence,
        "canonical_bytes",
        lambda self: b"ordinary-immutability",
    )
    pre = tuple(
        terminal.LazyJumpSlotTerminalObservation(
            ordinal,
            word.runtime_address,
            word.expected_value,
            word.target,
            word.mapping_start,
            word.mapping_end,
            "rw-p",
            session,
            "pre",
        )
        for ordinal, word in enumerate(words)
    )
    post = tuple(
        terminal.LazyJumpSlotTerminalObservation(
            ordinal,
            word.runtime_address,
            word.expected_value,
            word.target,
            span_start,
            span_end,
            "r--p",
            session,
            "post_kill_all",
        )
        for ordinal, word in enumerate(words)
    )
    return live_plan, planning_plan, ordinary, pre, post


def _bind(
    live_plan: LazyJumpSlotLiveMonitorPlan,
    planning_plan: LazyJumpSlotMonitorPlan,
    ordinary: OrdinaryPltSlotImmutabilityEvidence,
    pre: tuple[terminal.LazyJumpSlotTerminalObservation, ...],
    post: tuple[terminal.LazyJumpSlotTerminalObservation, ...],
):
    return terminal.bind_lazy_jump_slot_terminal_immutability(
        live_plan,
        planning_plan,
        ordinary,
        pre_observations=pre,
        post_observations=post,
        extra_mprotect_call_count=0,
    )


def test_binds_exact_ten_slot_terminal_session_without_extra_mprotect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    live_plan, planning_plan, ordinary, pre, post = _sources(monkeypatch)
    assert set(ordinary.observations[0].slot_addresses).isdisjoint(
        word.runtime_address for word in live_plan.words
    )
    result = _bind(live_plan, planning_plan, ordinary, pre, post)
    assert result.live_plan_sha256 == live_plan.plan_sha256
    assert result.planning_plan_sha256 == planning_plan.plan_sha256
    assert result._fast_validate()
    assert result.monitored_slot_count == terminal.EXPECTED_SLOT_COUNT == 10
    assert len(result.pre_observations) == len(result.post_observations) == 10
    assert {row.permissions for row in result.pre_observations} == {"rw-p"}
    assert {row.permissions for row in result.post_observations} == {"r--p"}
    assert all(row.observed_value > 0 for row in result.pre_observations)
    assert tuple(row.observed_value for row in result.pre_observations) == tuple(
        row.observed_value for row in result.post_observations
    )
    assert tuple(row.target for row in result.pre_observations) == tuple(
        row.target for row in result.post_observations
    )
    assert result.extra_mprotect_call_count == 0
    assert result.existing_protected_span_retained is True
    assert result.independent_rules_emitted is False
    assert result.verifier_authority is False
    assert result.canonical_bytes()
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(result)


def test_validated_source_path_binds_without_source_canonical_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    live_plan, planning_plan, ordinary, pre, post = _sources(monkeypatch)
    monkeypatch.setattr(
        LazyJumpSlotLiveMonitorPlan,
        "_fast_validate",
        lambda self: True,
    )
    monkeypatch.setattr(
        LazyJumpSlotLiveMonitorPlan,
        "_state_bytes",
        lambda self: b"lazy-live-plan",
    )
    monkeypatch.setattr(
        LazyJumpSlotMonitorPlan,
        "_fast_validate",
        lambda self: True,
    )
    monkeypatch.setattr(
        LazyJumpSlotMonitorPlan,
        "_state_bytes",
        lambda self: b"lazy-planning-plan",
    )
    monkeypatch.setattr(
        OrdinaryPltSlotImmutabilityEvidence,
        "_payload",
        lambda self, *, include_digest: {
            "fixture": "ordinary",
            "include_digest": include_digest,
        },
    )
    ordinary_state = terminal._canonical(
        ordinary._payload(include_digest=True)
    )
    result, state = (
        terminal._bind_lazy_jump_slot_terminal_immutability_from_validated_sources(
            live_plan,
            planning_plan,
            ordinary,
            live_plan_state=b"lazy-live-plan",
            planning_plan_state=b"lazy-planning-plan",
            ordinary_state=ordinary_state,
            pre_observations=pre,
            post_observations=post,
            extra_mprotect_call_count=0,
        )
    )
    assert result._fast_validate()
    assert state == result._state_bytes()
    with pytest.raises(
        terminal.LazyJumpSlotTerminalImmutabilityError,
        match="source bytes differ",
    ):
        terminal._bind_lazy_jump_slot_terminal_immutability_from_validated_sources(
            live_plan,
            planning_plan,
            ordinary,
            live_plan_state=b"wrong",
            planning_plan_state=b"lazy-planning-plan",
            ordinary_state=ordinary_state,
            pre_observations=pre,
            post_observations=post,
            extra_mprotect_call_count=0,
        )


def test_accepts_containing_merged_post_protection_mapping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    live_plan, planning_plan, ordinary, pre, post = _sources(monkeypatch)
    span_start = live_plan.words[0].protection_start
    span_end = live_plan.words[0].protection_end
    post = tuple(
        terminal.LazyJumpSlotTerminalObservation(
            row.ordinal,
            row.runtime_address,
            row.observed_value,
            row.target,
            span_start - 0x1000,
            span_end + 0x1000,
            row.permissions,
            row.session_sha256,
            row.phase,
        )
        for row in post
    )
    result = _bind(live_plan, planning_plan, ordinary, pre, post)
    assert result.protected_span_start == span_start
    assert result.protected_span_end == span_end


def test_rejects_post_mapping_that_does_not_contain_protected_span(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    live_plan, planning_plan, ordinary, pre, post = _sources(monkeypatch)
    changed = post[0]
    post = (
        terminal.LazyJumpSlotTerminalObservation(
            changed.ordinal,
            changed.runtime_address,
            changed.observed_value,
            changed.target,
            changed.runtime_address,
            changed.runtime_address + 8,
            changed.permissions,
            changed.session_sha256,
            changed.phase,
        ),
        *post[1:],
    )
    with pytest.raises(
        terminal.LazyJumpSlotTerminalImmutabilityError,
        match="differs from its plan",
    ):
        _bind(live_plan, planning_plan, ordinary, pre, post)


@pytest.mark.parametrize(
    "mutation",
    ("value", "target", "pre_permissions", "post_permissions", "count"),
)
def test_rejects_incomplete_or_changed_terminal_observations(
    monkeypatch: pytest.MonkeyPatch,
    mutation: str,
) -> None:
    live_plan, planning_plan, ordinary, pre, post = _sources(monkeypatch)
    if mutation == "value":
        changed = pre[0]
        pre = (
            terminal.LazyJumpSlotTerminalObservation(
                changed.ordinal,
                changed.runtime_address,
                changed.observed_value + 1,
                changed.target,
                changed.mapping_start,
                changed.mapping_end,
                changed.permissions,
                changed.session_sha256,
                changed.phase,
            ),
            *pre[1:],
        )
    elif mutation == "target":
        changed = post[0]
        post = (
            terminal.LazyJumpSlotTerminalObservation(
                changed.ordinal,
                changed.runtime_address,
                changed.observed_value,
                ObjectRelativeLocation(3, 0xDEAD),
                changed.mapping_start,
                changed.mapping_end,
                changed.permissions,
                changed.session_sha256,
                changed.phase,
            ),
            *post[1:],
        )
    elif mutation == "pre_permissions":
        changed = pre[0]
        pre = (
            terminal.LazyJumpSlotTerminalObservation(
                changed.ordinal,
                changed.runtime_address,
                changed.observed_value,
                changed.target,
                changed.mapping_start,
                changed.mapping_end,
                "r--p",
                changed.session_sha256,
                changed.phase,
            ),
            *pre[1:],
        )
    elif mutation == "post_permissions":
        changed = post[0]
        post = (
            terminal.LazyJumpSlotTerminalObservation(
                changed.ordinal,
                changed.runtime_address,
                changed.observed_value,
                changed.target,
                changed.mapping_start,
                changed.mapping_end,
                "rw-p",
                changed.session_sha256,
                changed.phase,
            ),
            *post[1:],
        )
    else:
        post = post[:-1]
    with pytest.raises(terminal.LazyJumpSlotTerminalImmutabilityError):
        _bind(live_plan, planning_plan, ordinary, pre, post)


def test_rejects_span_session_extra_mprotect_and_identity_splice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    live_plan, planning_plan, ordinary, pre, post = _sources(monkeypatch)
    object.__setattr__(ordinary.observations[0], "syscall_return", 1)
    with pytest.raises(
        terminal.LazyJumpSlotTerminalImmutabilityError,
        match="protected span",
    ):
        _bind(live_plan, planning_plan, ordinary, pre, post)

    live_plan, planning_plan, ordinary, pre, post = _sources(monkeypatch)
    changed = post[0]
    post = (
        terminal.LazyJumpSlotTerminalObservation(
            changed.ordinal,
            changed.runtime_address,
            changed.observed_value,
            changed.target,
            changed.mapping_start,
            changed.mapping_end,
            changed.permissions,
            "d" * 64,
            changed.phase,
        ),
        *post[1:],
    )
    with pytest.raises(
        terminal.LazyJumpSlotTerminalImmutabilityError,
        match="differs from its plan",
    ):
        _bind(live_plan, planning_plan, ordinary, pre, post)

    live_plan, planning_plan, ordinary, pre, post = _sources(monkeypatch)
    with pytest.raises(
        terminal.LazyJumpSlotTerminalImmutabilityError,
        match="counts differ",
    ):
        terminal.bind_lazy_jump_slot_terminal_immutability(
            live_plan,
            planning_plan,
            ordinary,
            pre_observations=pre,
            post_observations=post,
            extra_mprotect_call_count=1,
        )

    live_plan, planning_plan, ordinary, pre, post = _sources(monkeypatch)
    object.__setattr__(ordinary, "_plan", SimpleNamespace(mprotect_call_count=2))
    with pytest.raises(
        terminal.LazyJumpSlotTerminalImmutabilityError,
        match="sources or counts differ",
    ):
        _bind(live_plan, planning_plan, ordinary, pre, post)

    live_plan, planning_plan, ordinary, pre, post = _sources(monkeypatch)
    object.__setattr__(
        planning_plan,
        "_g6i10m_plan",
        SimpleNamespace(_inventory=object()),
    )
    with pytest.raises(
        terminal.LazyJumpSlotTerminalImmutabilityError,
        match="sources or counts differ",
    ):
        _bind(live_plan, planning_plan, ordinary, pre, post)

    live_plan, planning_plan, ordinary, pre, post = _sources(monkeypatch)
    object.__setattr__(planning_plan, "words", planning_plan.words[::-1])
    with pytest.raises(
        terminal.LazyJumpSlotTerminalImmutabilityError,
        match="sources or counts differ",
    ):
        _bind(live_plan, planning_plan, ordinary, pre, post)


def test_rejects_post_mint_mutation_and_direct_construction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    live_plan, planning_plan, ordinary, pre, post = _sources(monkeypatch)
    result = _bind(live_plan, planning_plan, ordinary, pre, post)
    object.__setattr__(result, "extra_mprotect_call_count", 1)
    with pytest.raises(
        terminal.LazyJumpSlotTerminalImmutabilityError,
        match="sources or counts differ|stale or forged",
    ):
        result.canonical_bytes()
    with pytest.raises(TypeError, match="factory-minted"):
        terminal.LazyJumpSlotTerminalImmutabilityEvidence(
            object(),
            live_plan,
            planning_plan,
            ordinary,
            pre,
            post,
            (
                live_plan.words[0].protection_start,
                live_plan.words[0].protection_end,
            ),
            (b"live", b"planning", b"ordinary"),
        )
