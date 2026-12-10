"""Hostile tests for live ordinary-PLT slot immutability evidence."""

from __future__ import annotations

from dataclasses import replace
import pickle

import pytest

from src.verification import forward_edge_ordinary_plt_slot_immutability as binder
from src.verification import forward_edge_ordinary_plt_slot_protection as planner
from src.verification.forward_edge_confined_application import (
    bind_confinement_application_runtime,
)
from test_forward_edge_confined_application import (
    _application_plan,
    _reader,
    _seal,
    _snapshot,
)
from test_forward_edge_dynamic_plt_slot_trace import _matching_inventory


def _sources(monkeypatch: pytest.MonkeyPatch):
    inventory, _census = _matching_inventory(monkeypatch)
    plan = planner.plan_ordinary_plt_slot_protection(inventory)
    application = _application_plan(monkeypatch)
    snapshot = _snapshot()
    seal = _seal(monkeypatch, snapshot)
    read, _calls = _reader(application)
    runtime = bind_confinement_application_runtime(
        application,
        snapshot,
        seal,
        read,
    )
    span = plan.spans[0]
    slot = plan.pages[0].slots[0]
    observation = binder.ProtectedSpanObservation(
        ordinal=0,
        start=span.start,
        end=span.end,
        original_mapping_start=span.mapping_start,
        original_mapping_end=span.mapping_end,
        post_mapping_start=span.start,
        post_mapping_end=span.end,
        slot_addresses=(slot.runtime_address,),
        slot_values=(slot.expected_value,),
        syscall_return=0,
        before_permissions="rw-p",
        after_permissions="r--p",
    )
    return plan, runtime, observation


def _bind(monkeypatch: pytest.MonkeyPatch):
    plan, runtime, observation = _sources(monkeypatch)
    result = binder.bind_ordinary_plt_slot_immutability(
        plan,
        runtime,
        session_sha256="a" * 64,
        observations=(observation,),
        root_tid=73,
        root_rip=0x401100,
        root_rsp=0x7FFF0000,
        root_ssp=0x7FFE0000,
        seccomp_filter_count_before=2,
        seccomp_filter_count_after=3,
    )
    return plan, runtime, observation, result


def test_complete_live_transcript_binds_immutability_without_authority(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan, runtime, observation, result = _bind(monkeypatch)

    assert result._plan is plan
    assert result._runtime is runtime
    assert result.observations == (observation,)
    assert result.slot_count == 1
    assert result.span_count == 1
    assert result.seccomp_filter_count_after == 3
    assert result.live_page_protection_observed is True
    assert result.post_protection_slot_values_revalidated is True
    assert result.root_state_restored is True
    assert result.kill_all_filter_installed_last is True
    assert result.post_root_slot_immutability_bound is True
    assert result.independent_indirect_rules_complete is False
    assert result.confinement_bound is False
    assert result.verifier_authority is False
    assert result.rollout_authority is False
    assert result.test_evolution_authority is False
    assert result.non_authoritative is True
    assert result.canonical_bytes()


@pytest.mark.parametrize(
    ("field", "value", "match"),
    (
        ("after_permissions", "rw-p", "observation is malformed"),
        ("before_permissions", "r--p", "observation is malformed"),
        ("syscall_return", -1, "observation is malformed"),
        ("post_mapping_start", 0x102001, "observation is malformed"),
        ("slot_values", (0x203001,), "differs or is duplicated"),
    ),
)
def test_permission_syscall_map_and_slot_drift_reject(
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: object,
    match: str,
) -> None:
    plan, runtime, observation = _sources(monkeypatch)
    with pytest.raises(binder.OrdinaryPltSlotImmutabilityError, match=match):
        binder.bind_ordinary_plt_slot_immutability(
            plan,
            runtime,
            session_sha256="a" * 64,
            observations=(replace(observation, **{field: value}),),
            root_tid=73,
            root_rip=0x401100,
            root_rsp=0x7FFF0000,
            root_ssp=0x7FFE0000,
            seccomp_filter_count_before=2,
            seccomp_filter_count_after=3,
        )


def test_missing_duplicate_or_reordered_spans_reject(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan, runtime, observation = _sources(monkeypatch)
    for rows in ((), (observation, observation)):
        with pytest.raises(
            binder.OrdinaryPltSlotImmutabilityError,
            match="transcript is incomplete",
        ):
            binder.bind_ordinary_plt_slot_immutability(
                plan,
                runtime,
                session_sha256="a" * 64,
                observations=rows,
                root_tid=73,
                root_rip=0x401100,
                root_rsp=0x7FFF0000,
                root_ssp=0x7FFE0000,
                seccomp_filter_count_before=2,
                seccomp_filter_count_after=3,
            )


def test_filter_count_and_authority_morphs_reject_on_revalidation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _plan, _runtime, _observation, result = _bind(monkeypatch)
    object.__setattr__(result, "seccomp_filter_count_after", 4)
    with pytest.raises(
        binder.OrdinaryPltSlotImmutabilityError,
        match="stale or forged",
    ):
        result.canonical_bytes()

    _plan, _runtime, _observation, result = _bind(monkeypatch)
    object.__setattr__(result, "verifier_authority", True)
    with pytest.raises(
        binder.OrdinaryPltSlotImmutabilityError,
        match="stale or forged",
    ):
        result.canonical_bytes()


def test_result_is_factory_only_and_not_pickleable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _plan, _runtime, _observation, result = _bind(monkeypatch)
    with pytest.raises(TypeError, match="factory-minted"):
        binder.OrdinaryPltSlotImmutabilityEvidence(
            object(),
            plan=result._plan,
            runtime=result._runtime,
            session_sha256="a" * 64,
            observations=result.observations,
            root_tid=73,
            root_rip=0x401100,
            root_rsp=0x7FFF0000,
            root_ssp=0x7FFE0000,
            seccomp_filter_count_before=2,
            seccomp_filter_count_after=3,
            source_states=(b"", b""),
        )
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(result)
