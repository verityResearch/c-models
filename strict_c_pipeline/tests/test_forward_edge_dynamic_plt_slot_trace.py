"""Hostile tests for the dynamic ordinary-PLT use-site contract."""

from __future__ import annotations

import hashlib
import pickle

import pytest

from src.verification import forward_edge_dynamic_plt_slot_trace as binder
from src.verification import forward_edge_ordinary_plt_slot_census as census_binder
from src.verification.forward_edge_protected_confinement import SingleTaskTopology
from src.verification.forward_edge_runtime_object_bijection import RuntimeObjectMap
from test_forward_edge_ordinary_plt_slot_census import _fixture


SESSION_SHA256 = "9" * 64
INSTRUCTION = b"\xff\x25\xfa\x0f\x00\x00"


def _topology(tid: int = 77, *, observation: str = "8" * 64):
    return SingleTaskTopology(
        root_tid=tid,
        task_set_sha256="7" * 64,
        observation_sha256=observation,
        task_count=1,
        clone_event_count=0,
        fork_event_count=0,
        vfork_event_count=0,
    )


def _matching_inventory(monkeypatch: pytest.MonkeyPatch):
    source, _held, _observed, root = _fixture(monkeypatch)
    object.__setattr__(root, "maps", (RuntimeObjectMap(
        0x102000,
        0x103000,
        "rw-p",
        0x2000,
        "00:01",
        1,
    ),))
    census = census_binder.census_ordinary_plt_slots(source)
    return binder.bind_dynamic_plt_slot_plans(census), census


def test_matching_writable_slot_becomes_exact_use_site_plan_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inventory, census = _matching_inventory(monkeypatch)

    assert inventory._source is census
    assert inventory.matching_writable_plan_count == 1
    assert inventory.causality_blocked_count == 0
    assert inventory.read_only_snapshot_count == 0
    plan = inventory.plans[0]
    assert plan.instruction_runtime_address == 0x101000
    assert plan.instruction_size == len(INSTRUCTION)
    assert plan.instruction_sha256 == hashlib.sha256(INSTRUCTION).hexdigest()
    assert plan.slot_runtime_address == 0x102000
    assert plan.expected_runtime_target == 0x203000
    assert inventory.immediate_pre_resume_revalidation_required is True
    assert inventory.single_step_required is True
    assert inventory.matching_held_target_required is True
    assert inventory.runtime_revalidation_observed is False
    assert inventory.runtime_history_bound is False
    assert inventory.single_task_topology_bound is False
    assert inventory.interposition_causality_bound is False
    assert inventory.independent_indirect_rules_complete is False
    assert inventory.confinement_bound is False
    assert inventory.verifier_authority is False
    assert inventory.non_authoritative is True
    assert inventory.canonical_bytes() == inventory._state


def test_interceptor_mismatch_stays_blocked_pending_causality(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, _held, observed, root = _fixture(monkeypatch)
    object.__setattr__(root, "maps", (RuntimeObjectMap(
        0x102000, 0x103000, "rw-p", 0x2000, "00:01", 1
    ),))
    object.__setattr__(observed, "target_object_index", 0)
    object.__setattr__(observed, "target_virtual_address", 0x3000)
    object.__setattr__(observed, "runtime_value", 0x103000)
    object.__setattr__(observed, "target_file_offset", 0x3000)
    object.__setattr__(
        observed,
        "target_window_sha256",
        hashlib.sha256(bytes(16)).hexdigest(),
    )
    census = census_binder.census_ordinary_plt_slots(source)

    inventory = binder.bind_dynamic_plt_slot_plans(census)

    assert inventory.plans == ()
    assert inventory.causality_blocked_count == 1
    assert inventory.blocked[0].reason == (
        "pre_root_interposition_causality_required"
    )
    assert inventory.interposition_causality_bound is False


def test_session_binds_pre_read_single_step_stop_and_post_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inventory, _census = _matching_inventory(monkeypatch)
    session = binder.begin_dynamic_plt_slot_session(
        inventory,
        tracee_tid=77,
        session_sha256=SESSION_SHA256,
    )
    topology = _topology()
    reads: list[int] = []

    def read_word(address: int) -> int:
        reads.append(address)
        return 0x203000

    ticket = session.prepare_resume(
        site_runtime_address=0x101000,
        live_instruction_bytes=INSTRUCTION,
        topology=topology,
        read_word=read_word,
    )

    assert reads == [0x102000]
    assert ticket.resume_mode == "single_step"
    assert ticket.expected_runtime_target == 0x203000
    transition = session.complete_stop(
        ticket,
        after_tid=77,
        after_rip=0x203000,
        stop_signal=5,
        signal_code=2,
        ptrace_event=0,
        topology=topology,
        read_word=read_word,
    )
    assert reads == [0x102000, 0x102000]
    assert transition.before_rip == 0x101000
    assert transition.after_rip == 0x203000
    assert session.ordinal == 1


def test_complete_live_bridge_seals_only_diagnostic_observation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inventory, _census = _matching_inventory(monkeypatch)
    session = binder.begin_dynamic_plt_slot_session(
        inventory, tracee_tid=77, session_sha256=SESSION_SHA256
    )
    topology = _topology()
    ticket = session.prepare_resume(
        site_runtime_address=0x101000,
        live_instruction_bytes=INSTRUCTION,
        topology=topology,
        read_word=lambda _address: 0x203000,
    )
    transition = session.complete_stop(
        ticket,
        after_tid=77,
        after_rip=0x203000,
        stop_signal=5,
        signal_code=2,
        ptrace_event=0,
        topology=topology,
        read_word=lambda _address: 0x203000,
    )

    result = binder.finish_dynamic_plt_live_bridge(session)

    assert result._inventory is inventory
    assert result.transitions == (transition,)
    assert result.transition_count == 1
    assert result.live_parent_transport_bound is True
    assert result.runtime_revalidation_observed is True
    assert result.single_task_step_topology_bound is True
    assert result.diagnostic_root_excursion is True
    assert result.natural_execution_history_bound is False
    assert result.runtime_history_bound is False
    assert result.confinement_bound is False
    assert result.verifier_authority is False
    assert result.rollout_authority is False
    assert result.test_evolution_authority is False
    assert result.non_authoritative is True
    assert result.canonical_bytes()
    with pytest.raises(binder.DynamicPltSlotTraceError, match="finished"):
        session.prepare_resume(
            site_runtime_address=0x101000,
            live_instruction_bytes=INSTRUCTION,
            topology=topology,
            read_word=lambda _address: 0x203000,
        )
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(result)


def test_live_bridge_rejects_incomplete_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inventory, _census = _matching_inventory(monkeypatch)
    session = binder.begin_dynamic_plt_slot_session(
        inventory, tracee_tid=77, session_sha256=SESSION_SHA256
    )

    with pytest.raises(
        binder.DynamicPltSlotTraceError, match="did not exercise every"
    ):
        binder.finish_dynamic_plt_live_bridge(session)


@pytest.mark.parametrize(
    ("live_bytes", "tid", "slot_value", "match"),
    (
        (b"\x90" * 6, 77, 0x203000, "instruction"),
        (INSTRUCTION, 78, 0x203000, "topology root"),
        (INSTRUCTION, 77, 0x203001, "slot differs"),
    ),
)
def test_prepare_rejects_unbound_instruction_topology_or_slot(
    monkeypatch: pytest.MonkeyPatch,
    live_bytes: bytes,
    tid: int,
    slot_value: int,
    match: str,
) -> None:
    inventory, _census = _matching_inventory(monkeypatch)
    session = binder.begin_dynamic_plt_slot_session(
        inventory, tracee_tid=77, session_sha256=SESSION_SHA256
    )
    with pytest.raises(binder.DynamicPltSlotTraceError, match=match):
        session.prepare_resume(
            site_runtime_address=0x101000,
            live_instruction_bytes=live_bytes,
            topology=_topology(tid),
            read_word=lambda _address: slot_value,
        )


@pytest.mark.parametrize(
    ("after_rip", "signal_code", "post_value", "topology", "match"),
    (
        (0x203001, 2, 0x203000, _topology(), "target differs"),
        (0x203000, 1, 0x203000, _topology(), "TRAP_TRACE"),
        (0x203000, 2, 0x203001, _topology(), "slot changed"),
        (
            0x203000,
            2,
            0x203000,
            _topology(observation="6" * 64),
            "topology changed",
        ),
    ),
)
def test_failed_post_stop_consumes_ticket_and_poisons_session(
    monkeypatch: pytest.MonkeyPatch,
    after_rip: int,
    signal_code: int,
    post_value: int,
    topology: SingleTaskTopology,
    match: str,
) -> None:
    inventory, _census = _matching_inventory(monkeypatch)
    session = binder.begin_dynamic_plt_slot_session(
        inventory, tracee_tid=77, session_sha256=SESSION_SHA256
    )
    ticket = session.prepare_resume(
        site_runtime_address=0x101000,
        live_instruction_bytes=INSTRUCTION,
        topology=_topology(),
        read_word=lambda _address: 0x203000,
    )
    with pytest.raises(binder.DynamicPltSlotTraceError, match=match):
        session.complete_stop(
            ticket,
            after_tid=77,
            after_rip=after_rip,
            stop_signal=5,
            signal_code=signal_code,
            ptrace_event=0,
            topology=topology,
            read_word=lambda _address: post_value,
        )
    with pytest.raises(binder.DynamicPltSlotTraceError, match="poisoned"):
        session.prepare_resume(
            site_runtime_address=0x101000,
            live_instruction_bytes=INSTRUCTION,
            topology=_topology(),
            read_word=lambda _address: 0x203000,
        )


def test_mutation_types_and_serialization_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inventory, _census = _matching_inventory(monkeypatch)
    session = binder.begin_dynamic_plt_slot_session(
        inventory, tracee_tid=77, session_sha256=SESSION_SHA256
    )
    ticket = session.prepare_resume(
        site_runtime_address=0x101000,
        live_instruction_bytes=INSTRUCTION,
        topology=_topology(),
        read_word=lambda _address: 0x203000,
    )
    with pytest.raises(TypeError, match="exact G6I1"):
        binder.bind_dynamic_plt_slot_plans(object())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="exact dynamic PLT"):
        binder.begin_dynamic_plt_slot_session(  # type: ignore[arg-type]
            object(), tracee_tid=77, session_sha256=SESSION_SHA256
        )
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(inventory)
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(ticket)
    object.__setattr__(inventory.plans[0], "slot_runtime_address", 1)
    with pytest.raises(binder.DynamicPltSlotTraceError, match="stale or forged"):
        inventory._fast_validate()


def test_ticket_field_mutation_cannot_follow_pending_permission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inventory, _census = _matching_inventory(monkeypatch)
    session = binder.begin_dynamic_plt_slot_session(
        inventory, tracee_tid=77, session_sha256=SESSION_SHA256
    )
    ticket = session.prepare_resume(
        site_runtime_address=0x101000,
        live_instruction_bytes=INSTRUCTION,
        topology=_topology(),
        read_word=lambda _address: 0x203000,
    )
    object.__setattr__(ticket, "expected_runtime_target", 0x203001)
    object.__setattr__(ticket, "_seal", tuple(
        getattr(ticket, name)
        for name in (
            "ordinal", "tracee_tid", "site_runtime_address",
            "instruction_sha256", "slot_runtime_address",
            "expected_runtime_target", "expected_slot_value_sha256",
            "topology_sha256", "session_sha256", "chain_sha256",
            "resume_mode", "ticket_sha256",
        )
    ))
    with pytest.raises(binder.DynamicPltSlotTraceError, match="stale or foreign"):
        session.complete_stop(
            ticket,
            after_tid=77,
            after_rip=0x203001,
            stop_signal=5,
            signal_code=2,
            ptrace_event=0,
            topology=_topology(),
            read_word=lambda _address: 0x203001,
        )
