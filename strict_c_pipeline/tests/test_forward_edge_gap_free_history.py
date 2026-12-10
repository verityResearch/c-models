"""Pure regressions for the non-authoritative Phase-1D5B history contract."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import pickle

import pytest

from src.verification import forward_edge_gap_free_history as HISTORY
from src.verification.forward_edge_gap_free_history import (
    GapFreeHistoryContractResult,
    GapFreeHistoryError,
    GapFreeHistoryPolicy,
    GapFreeHistorySession,
    HistoryBlock,
    HistoryCleanup,
    HistoryLocation,
    HistoryRegisters,
    HistoryResume,
    HistoryRspTransform,
    HistoryStop,
    PTRACE_OPTION_MASK,
    TRAP_TRACE_WAIT_STATUS,
    mint_gap_free_history_policy,
)
from src.verification.forward_edge_live_parent import CodeInstruction
from src.verification.forward_edge_live_object_policy import (
    PHASE1D4_SAFE_FIXTURE_POLICY_NAME,
    LiveObjectPolicyError,
    make_live_object_policy,
)
from src.verification.forward_edge_object_closure import ET_EXEC
from src.verification.forward_edge_ordered_startup import (
    make_phase1d5_safe_fixture_ordered_startup_policy,
)
from test_forward_edge_live_parent import (
    held,
    launcher,
    phase1d5_plan,
    plan_for,
    rehashed_plan,
)


DIGESTS = tuple(hashlib.sha256(label.encode("ascii")).hexdigest() for label in (
    "live-policy",
    "startup-policy",
    "seccomp-policy",
    "object-app",
    "object-libc",
    "snapshot",
    "object-seal",
    "maps",
    "tasks",
    "fds",
    "credentials",
))

_REFERENCE_LIVE_POLICY = make_live_object_policy(PHASE1D4_SAFE_FIXTURE_POLICY_NAME)
_REFERENCE_ORDERED_POLICY = make_phase1d5_safe_fixture_ordered_startup_policy()
_LIBC_INDEX = next(
    index
    for index, item in enumerate(_REFERENCE_LIVE_POLICY.manifest.objects)
    if item.canonical_path == "/usr/lib/x86_64-linux-gnu/libc.so.6"
)

ROOT_ENTRY = HistoryLocation(0, _REFERENCE_ORDERED_POLICY.root_entry_rip)
STARTUP_RETURN = HistoryLocation(0, _REFERENCE_ORDERED_POLICY.root_return_rip)
STARTUP_TARGET = HistoryLocation(
    _LIBC_INDEX,
    _REFERENCE_ORDERED_POLICY.libc_start_main_offset,
)
LIBC_HELPER_CALL_RIP = _REFERENCE_ORDERED_POLICY.helper_call_offset
LIBC_HELPER_CALL = HistoryLocation(
    _LIBC_INDEX,
    0x2A27C,
)
LIBC_HELPER_RETURN = HistoryLocation(
    _LIBC_INDEX,
    _REFERENCE_ORDERED_POLICY.helper_return_offset,
)
LIBC_HELPER_TARGET = HistoryLocation(_LIBC_INDEX, 0x2A150)
LIBC_MAIN_CALL_RIP = _REFERENCE_ORDERED_POLICY.main_call_offset
LIBC_MAIN_CALL = HistoryLocation(
    _LIBC_INDEX,
    0x2A189,
)
LIBC_MAIN_RETURN = HistoryLocation(
    _LIBC_INDEX,
    _REFERENCE_ORDERED_POLICY.main_return_offset,
)
ROOT_BYTES = _REFERENCE_ORDERED_POLICY.root_block_bytes
LIBC_HELPER_BLOCK_BYTES = bytes.fromhex(
    "488b7dc84889da4489e6e8c5feffff"
)
LIBC_MAIN_BLOCK_BYTES = bytes.fromhex(
    "64488b042500030000488945d864488b0425f8020000488945e0"
    "488d4590644889042500030000488b05e98d1d00488bb578ffffff"
    "8b7d84488b10488b4588ffd0"
)
CALLER_ENTRY = HistoryLocation(0, _REFERENCE_ORDERED_POLICY.caller_rip)
CALLER_RETURN = HistoryLocation(0, CALLER_ENTRY.virtual_address + 5)
PROTECTED_CALL = HistoryLocation(0, _REFERENCE_ORDERED_POLICY.caller_rip + 0x20)
TERMINAL = HistoryLocation(0, PROTECTED_CALL.virtual_address + 5)
PROTECTED_TARGET = HistoryLocation(0, _REFERENCE_ORDERED_POLICY.caller_rip + 0x40)
STARTUP_TARGET_ABSOLUTE = 0x7000_0000 + STARTUP_TARGET.virtual_address
LIBC_HELPER_CALL_ABSOLUTE = 0x7000_0000 + LIBC_HELPER_CALL.virtual_address
LIBC_HELPER_RETURN_ABSOLUTE = 0x7000_0000 + LIBC_HELPER_RETURN.virtual_address
LIBC_HELPER_TARGET_ABSOLUTE = 0x7000_0000 + LIBC_HELPER_TARGET.virtual_address
LIBC_MAIN_CALL_ABSOLUTE = 0x7000_0000 + LIBC_MAIN_CALL.virtual_address
LIBC_MAIN_RETURN_ABSOLUTE = 0x7000_0000 + LIBC_MAIN_RETURN.virtual_address
_ACTIVE_LIVE_PLAN = None


@pytest.fixture(autouse=True)
def bind_exact_live_parent_plan(held, launcher):
    global _ACTIVE_LIVE_PLAN
    base = plan_for(held, launcher)
    try:
        plan = phase1d5_plan(base)
    finally:
        base.close()
    assert plan.call_rip == PROTECTED_CALL.virtual_address
    assert plan.root_return_rip == TERMINAL.virtual_address
    assert plan.target_entry_rip == PROTECTED_TARGET.virtual_address
    _ACTIVE_LIVE_PLAN = plan
    try:
        yield plan
    finally:
        _ACTIVE_LIVE_PLAN = None
        plan.close()


def live_parent_plan():
    assert _ACTIVE_LIVE_PLAN is not None
    return _ACTIVE_LIVE_PLAN


def dependency_policies():
    return (
        make_live_object_policy(PHASE1D4_SAFE_FIXTURE_POLICY_NAME),
        make_phase1d5_safe_fixture_ordered_startup_policy(),
    )


def load_biases() -> tuple[int, ...]:
    return tuple(
        0
        if item.elf_type == ET_EXEC
        else 0x7000_0000
        if index == _LIBC_INDEX
        else 0x5000_0000 + index * 0x0100_0000
        for index, item in enumerate(_REFERENCE_LIVE_POLICY.manifest.objects)
    )


def policy_for(*, max_events: int = 8, max_bytes: int = 132, max_instructions: int = 33):
    live_object_policy, ordered_startup_policy = dependency_policies()
    plan = live_parent_plan()
    caller_instructions = tuple(
        item
        for item in plan.code_instructions
        if plan.caller_rip <= item.address < plan.caller_return_rip
    )
    protected_instructions = tuple(
        item
        for item in plan.code_instructions
        if plan.wrapper_rip <= item.address < plan.root_return_rip
    )
    target_trace = next(
        block for block in plan.blocks if block.start_rip == plan.target_entry_rip
    )
    target_instructions = tuple(
        item
        for item in plan.code_instructions
        if target_trace.start_rip <= item.address < target_trace.end_rip
    )
    blocks = tuple(sorted((
        HistoryBlock(
            ROOT_ENTRY,
            ROOT_BYTES,
            12,
            "call_indirect",
            HistoryRspTransform.align_down(
                pre_add=8,
                alignment=16,
                post_add=-24,
            ),
            fallthrough=STARTUP_RETURN,
            milestone="ordered_startup_call",
            terminator_offset=31,
        ),
        HistoryBlock(
            CALLER_ENTRY,
            b"".join(item.raw_bytes for item in caller_instructions),
            len(caller_instructions),
            "call_direct",
            HistoryRspTransform.fixed(-8),
            fallthrough=CALLER_RETURN,
            direct_target=PROTECTED_CALL,
            milestone="caller_wrapper_call",
            terminator_offset=plan.caller_call_rip - plan.caller_rip,
        ),
        HistoryBlock(
            PROTECTED_CALL,
            b"".join(item.raw_bytes for item in protected_instructions),
            len(protected_instructions),
            "call_direct",
            HistoryRspTransform.fixed(-8),
            fallthrough=TERMINAL,
            direct_target=PROTECTED_TARGET,
            milestone="protected_target_call",
            terminator_offset=plan.call_rip - plan.wrapper_rip,
        ),
        HistoryBlock(
            PROTECTED_TARGET,
            b"".join(item.raw_bytes for item in target_instructions),
            target_trace.instruction_count,
            "ret",
            HistoryRspTransform.fixed(target_trace.rsp_delta),
            milestone="authenticated_target_return",
            terminator_offset=(
                target_instructions[-1].address - target_trace.start_rip
            ),
        ),
        HistoryBlock(
            LIBC_MAIN_CALL,
            LIBC_MAIN_BLOCK_BYTES,
            12,
            "call_indirect",
            HistoryRspTransform.fixed(-8),
            fallthrough=LIBC_MAIN_RETURN,
            milestone="libc_main_call",
            terminator_offset=LIBC_MAIN_CALL_RIP - LIBC_MAIN_CALL.virtual_address,
        ),
        HistoryBlock(
            STARTUP_TARGET,
            b"\xeb\x00",
            1,
            "jump_direct",
            HistoryRspTransform.fixed(0),
            direct_target=LIBC_HELPER_CALL,
            milestone="startup_bridge",
        ),
        HistoryBlock(
            LIBC_HELPER_TARGET,
            b"\xeb\x00",
            1,
            "jump_direct",
            HistoryRspTransform.fixed(0),
            direct_target=LIBC_MAIN_CALL,
            milestone="declarative_helper_bridge",
        ),
        HistoryBlock(
            LIBC_HELPER_CALL,
            LIBC_HELPER_BLOCK_BYTES,
            4,
            "call_direct",
            HistoryRspTransform.fixed(-8),
            fallthrough=LIBC_HELPER_RETURN,
            direct_target=LIBC_HELPER_TARGET,
            milestone="libc_helper_call",
            terminator_offset=(
                LIBC_HELPER_CALL_RIP - LIBC_HELPER_CALL.virtual_address
            ),
        ),
    ), key=lambda block: block.location))
    return mint_gap_free_history_policy(
        live_object_policy=live_object_policy,
        ordered_startup_policy=ordered_startup_policy,
        live_parent_plan=plan,
        blocks=blocks,
        entry=ROOT_ENTRY,
        terminal=TERMINAL,
        required_milestone=PROTECTED_CALL,
        indirect_targets=(CALLER_ENTRY, STARTUP_TARGET),
        max_events=max_events,
        max_attested_bytes=max_bytes,
        max_instructions=max_instructions,
    )


def remint_policy(
    base: GapFreeHistoryPolicy,
    *,
    blocks: tuple[HistoryBlock, ...] | None = None,
    entry: HistoryLocation = ROOT_ENTRY,
    terminal: HistoryLocation = TERMINAL,
    required_milestone: HistoryLocation = PROTECTED_CALL,
    indirect_targets: tuple[HistoryLocation, ...] = (CALLER_ENTRY, STARTUP_TARGET),
) -> GapFreeHistoryPolicy:
    live_object_policy, ordered_startup_policy = dependency_policies()
    return mint_gap_free_history_policy(
        live_object_policy=live_object_policy,
        ordered_startup_policy=ordered_startup_policy,
        live_parent_plan=live_parent_plan(),
        blocks=base.blocks if blocks is None else blocks,
        entry=entry,
        terminal=terminal,
        required_milestone=required_milestone,
        indirect_targets=indirect_targets,
        max_events=base.max_events,
        max_attested_bytes=base.max_attested_bytes,
        max_instructions=base.max_instructions,
    )


def replace_policy_block(
    base: GapFreeHistoryPolicy,
    location: HistoryLocation,
    **changes,
) -> tuple[HistoryBlock, ...]:
    return tuple(
        replace(block, **changes) if block.location == location else block
        for block in base.blocks
    )


def recanonicalize_policy(policy: GapFreeHistoryPolicy) -> None:
    payload = HISTORY._policy_payload(
        live_object_policy_sha256=policy.live_object_policy_sha256,
        ordered_startup_policy_sha256=policy.ordered_startup_policy_sha256,
        seccomp_launcher_policy_sha256=policy.seccomp_launcher_policy_sha256,
        object_paths=policy.object_paths,
        object_sha256s=policy.object_sha256s,
        object_elf_types=policy.object_elf_types,
        entry=policy.entry,
        terminal=policy.terminal,
        required_milestone=policy.required_milestone,
        indirect_targets=policy.indirect_targets,
        candidate_locations=policy.candidate_locations,
        candidate_indirect_targets=policy.candidate_indirect_targets,
        candidate_max_steps=policy.candidate_max_steps,
        candidate_max_attested_bytes=policy.candidate_max_attested_bytes,
        candidate_max_instructions=policy.candidate_max_instructions,
        max_events=policy.max_events,
        max_attested_bytes=policy.max_attested_bytes,
        max_instructions=policy.max_instructions,
        instruction_map_sha256=policy.instruction_map_sha256,
        live_parent_plan_sha256=policy.live_parent_plan_sha256,
        startup_root_return=policy.startup_root_return,
        libc_helper_call_block=policy.libc_helper_call_block,
        libc_main_call_block=policy.libc_main_call_block,
        caller_wrapper_call_block=policy.caller_wrapper_call_block,
        protected_call=policy.protected_call,
        protected_target=policy.protected_target,
        required_outer_returns=policy.required_outer_returns,
    )
    object.__setattr__(
        policy,
        "policy_sha256",
        hashlib.sha256(payload).hexdigest(),
    )


BASELINE = {
    "snapshot_sha256": DIGESTS[5],
    "object_seal_sha256": DIGESTS[6],
    "executable_map_sha256": DIGESTS[7],
    "task_set_sha256": DIGESTS[8],
    "fd_set_sha256": DIGESTS[9],
    "credential_sha256": DIGESTS[10],
}


def session_for(policy=None, *, initial_rsp: int = 0x8000) -> GapFreeHistorySession:
    if policy is None:
        policy = policy_for()
    return GapFreeHistorySession(
        policy,
        tid=73,
        load_biases=load_biases(),
        initial_registers=HistoryRegisters(
            73,
            ROOT_ENTRY.virtual_address,
            initial_rsp,
            0x9000,
        ),
        **BASELINE,
    )


def call_resume(**changes) -> HistoryResume:
    value = HistoryResume(
        0,
        HistoryRegisters(73, ROOT_ENTRY.virtual_address, 0x8000, 0x9000),
        ROOT_ENTRY,
        ROOT_BYTES,
        **BASELINE,
    )
    return replace(value, **changes)


def call_stop(**changes) -> HistoryStop:
    value = HistoryStop(
        0,
        HistoryRegisters(73, STARTUP_TARGET_ABSOLUTE, 0x7FE8, 0x8FF8),
        ordinary_slot_address=0x7FE8,
        ordinary_top=STARTUP_RETURN.virtual_address,
        shadow_top=STARTUP_RETURN.virtual_address,
        **BASELINE,
    )
    return replace(value, **changes)


def bridge_resume(**changes) -> HistoryResume:
    value = HistoryResume(
        1,
        HistoryRegisters(73, STARTUP_TARGET_ABSOLUTE, 0x7FE8, 0x8FF8),
        STARTUP_TARGET,
        b"\xeb\x00",
        ordinary_top=STARTUP_RETURN.virtual_address,
        shadow_top=STARTUP_RETURN.virtual_address,
        **BASELINE,
    )
    return replace(value, **changes)


def bridge_stop(**changes) -> HistoryStop:
    value = HistoryStop(
        1,
        HistoryRegisters(73, LIBC_HELPER_CALL_ABSOLUTE, 0x7FE8, 0x8FF8),
        ordinary_top=STARTUP_RETURN.virtual_address,
        shadow_top=STARTUP_RETURN.virtual_address,
        **BASELINE,
    )
    return replace(value, **changes)


def helper_call_resume(**changes) -> HistoryResume:
    value = HistoryResume(
        2,
        HistoryRegisters(73, LIBC_HELPER_CALL_ABSOLUTE, 0x7FE8, 0x8FF8),
        LIBC_HELPER_CALL,
        LIBC_HELPER_BLOCK_BYTES,
        ordinary_top=STARTUP_RETURN.virtual_address,
        shadow_top=STARTUP_RETURN.virtual_address,
        **BASELINE,
    )
    return replace(value, **changes)


def helper_call_stop(**changes) -> HistoryStop:
    value = HistoryStop(
        2,
        HistoryRegisters(73, LIBC_HELPER_TARGET_ABSOLUTE, 0x7FE0, 0x8FF0),
        ordinary_slot_address=0x7FE0,
        ordinary_top=LIBC_HELPER_RETURN_ABSOLUTE,
        shadow_top=LIBC_HELPER_RETURN_ABSOLUTE,
        **BASELINE,
    )
    return replace(value, **changes)


def helper_target_resume(**changes) -> HistoryResume:
    value = HistoryResume(
        3,
        HistoryRegisters(73, LIBC_HELPER_TARGET_ABSOLUTE, 0x7FE0, 0x8FF0),
        LIBC_HELPER_TARGET,
        b"\xeb\x00",
        ordinary_top=LIBC_HELPER_RETURN_ABSOLUTE,
        shadow_top=LIBC_HELPER_RETURN_ABSOLUTE,
        **BASELINE,
    )
    return replace(value, **changes)


def helper_target_stop(**changes) -> HistoryStop:
    value = HistoryStop(
        3,
        HistoryRegisters(73, LIBC_MAIN_CALL_ABSOLUTE, 0x7FE0, 0x8FF0),
        ordinary_top=LIBC_HELPER_RETURN_ABSOLUTE,
        shadow_top=LIBC_HELPER_RETURN_ABSOLUTE,
        **BASELINE,
    )
    return replace(value, **changes)


def main_call_resume(**changes) -> HistoryResume:
    value = HistoryResume(
        4,
        HistoryRegisters(73, LIBC_MAIN_CALL_ABSOLUTE, 0x7FE0, 0x8FF0),
        LIBC_MAIN_CALL,
        LIBC_MAIN_BLOCK_BYTES,
        ordinary_top=LIBC_HELPER_RETURN_ABSOLUTE,
        shadow_top=LIBC_HELPER_RETURN_ABSOLUTE,
        **BASELINE,
    )
    return replace(value, **changes)


def main_call_stop(**changes) -> HistoryStop:
    value = HistoryStop(
        4,
        HistoryRegisters(73, CALLER_ENTRY.virtual_address, 0x7FD8, 0x8FE8),
        ordinary_slot_address=0x7FD8,
        ordinary_top=LIBC_MAIN_RETURN_ABSOLUTE,
        shadow_top=LIBC_MAIN_RETURN_ABSOLUTE,
        **BASELINE,
    )
    return replace(value, **changes)


def caller_call_resume(**changes) -> HistoryResume:
    value = HistoryResume(
        5,
        HistoryRegisters(73, CALLER_ENTRY.virtual_address, 0x7FD8, 0x8FE8),
        CALLER_ENTRY,
        b"\xe8\x1b\x00\x00\x00",
        ordinary_top=LIBC_MAIN_RETURN_ABSOLUTE,
        shadow_top=LIBC_MAIN_RETURN_ABSOLUTE,
        **BASELINE,
    )
    return replace(value, **changes)


def caller_call_stop(**changes) -> HistoryStop:
    value = HistoryStop(
        5,
        HistoryRegisters(73, PROTECTED_CALL.virtual_address, 0x7FD0, 0x8FE0),
        ordinary_slot_address=0x7FD0,
        ordinary_top=CALLER_RETURN.virtual_address,
        shadow_top=CALLER_RETURN.virtual_address,
        **BASELINE,
    )
    return replace(value, **changes)


def protected_call_resume(**changes) -> HistoryResume:
    value = HistoryResume(
        6,
        HistoryRegisters(73, PROTECTED_CALL.virtual_address, 0x7FD0, 0x8FE0),
        PROTECTED_CALL,
        b"\xe8\x1b\x00\x00\x00",
        ordinary_top=CALLER_RETURN.virtual_address,
        shadow_top=CALLER_RETURN.virtual_address,
        **BASELINE,
    )
    return replace(value, **changes)


def protected_call_stop(**changes) -> HistoryStop:
    value = HistoryStop(
        6,
        HistoryRegisters(73, PROTECTED_TARGET.virtual_address, 0x7FC8, 0x8FD8),
        ordinary_slot_address=0x7FC8,
        ordinary_top=TERMINAL.virtual_address,
        shadow_top=TERMINAL.virtual_address,
        **BASELINE,
    )
    return replace(value, **changes)


def ret_resume(**changes) -> HistoryResume:
    value = HistoryResume(
        7,
        HistoryRegisters(73, PROTECTED_TARGET.virtual_address, 0x7FC8, 0x8FD8),
        PROTECTED_TARGET,
        b"\xc3",
        ordinary_slot_address=0x7FC8,
        ordinary_top=TERMINAL.virtual_address,
        shadow_top=TERMINAL.virtual_address,
        **BASELINE,
    )
    return replace(value, **changes)


def ret_stop(**changes) -> HistoryStop:
    value = HistoryStop(
        7,
        HistoryRegisters(73, TERMINAL.virtual_address, 0x7FD0, 0x8FE0),
        ordinary_top=CALLER_RETURN.virtual_address,
        shadow_top=CALLER_RETURN.virtual_address,
        **BASELINE,
    )
    return replace(value, **changes)


def cleanup(**changes) -> HistoryCleanup:
    value = HistoryCleanup(True, True, True, True, 0)
    return replace(value, **changes)


def drive_to_protected_call(session: GapFreeHistorySession) -> None:
    session.prepare(call_resume())
    session.complete(call_stop())
    session.prepare(bridge_resume())
    session.complete(bridge_stop())
    session.prepare(helper_call_resume())
    session.complete(helper_call_stop())
    session.prepare(helper_target_resume())
    session.complete(helper_target_stop())
    session.prepare(main_call_resume())
    session.complete(main_call_stop())
    session.prepare(caller_call_resume())
    session.complete(caller_call_stop())


def drive_to_protected_target(session: GapFreeHistorySession) -> None:
    drive_to_protected_call(session)
    session.prepare(protected_call_resume())
    session.complete(protected_call_stop())


def drive_valid(policy=None):
    session = session_for(policy)
    drive_to_protected_target(session)
    session.prepare(ret_resume())
    session.complete(ret_stop())
    return session


def test_valid_call_return_path_mints_only_non_authoritative_schema_result() -> None:
    policy = policy_for()
    session = drive_valid(policy)
    seal = session.finalize(cleanup())

    assert type(policy) is GapFreeHistoryPolicy
    assert type(seal) is GapFreeHistoryContractResult
    assert policy.ptrace_option_mask == PTRACE_OPTION_MASK == 0x1000FF
    assert policy.syscall_policy == policy.signal_policy == "reject_all"
    assert policy.policy_sha256 == hashlib.sha256(policy.canonical_bytes()).hexdigest()
    assert policy.entry == ROOT_ENTRY
    assert policy.startup_root_return == STARTUP_RETURN
    assert policy.libc_helper_call_block == LIBC_HELPER_CALL
    assert policy.libc_main_call_block == LIBC_MAIN_CALL
    assert policy.caller_wrapper_call_block == CALLER_ENTRY
    assert policy.required_outer_returns == (
        STARTUP_RETURN,
        LIBC_HELPER_RETURN,
        LIBC_MAIN_RETURN,
        CALLER_RETURN,
    )
    assert policy.protected_call == PROTECTED_CALL
    assert policy.protected_target == PROTECTED_TARGET
    assert policy.terminal == TERMINAL
    assert seal.events == 8
    assert seal.attested_bytes == 132
    assert seal.instructions == 33
    assert seal.calls == 5
    assert seal.returns == 1
    assert seal.milestone_ordinal == 6
    assert seal.terminal_return_ordinal == 7
    assert seal.terminal_outer_return_depth == 4
    assert seal.resume_stop_schema_validated is True
    assert seal.branch_transition_model_validated is True
    assert seal.terminal_return_model_validated is True
    assert seal.cleanup_model_validated is True
    assert seal.decoder_provenance_bound is False
    assert seal.live_collector_provenance_bound is False
    assert seal.syscall_confinement_observed is False
    assert seal.signal_confinement_observed is False
    assert seal.topology_confinement_observed is False
    assert seal.executable_map_history_observed is False
    assert seal.gap_free_history is False
    assert seal.non_authoritative is True
    assert not hasattr(seal, "verifier_authority")
    assert not hasattr(seal, "branch_history_complete")
    assert not hasattr(seal, "syscall_confinement_contract_complete")


def test_no_resume_is_permitted_after_the_terminal_modeled_ret() -> None:
    session = drive_valid()
    with pytest.raises(GapFreeHistoryError, match="terminal modeled RET"):
        session.prepare(call_resume())


def test_policy_is_canonical_and_binds_instruction_map_and_seccomp_semantics() -> None:
    first = policy_for()
    second = policy_for()
    assert first.canonical_bytes() == second.canonical_bytes()
    assert first.policy_sha256 == second.policy_sha256
    assert first.instruction_map_sha256 == second.instruction_map_sha256
    changed = policy_for(max_events=3)
    assert changed.policy_sha256 != first.policy_sha256
    assert first.declarative_instruction_map is True
    assert first.non_authoritative is True
    assert first.schema_version == 2
    assert first.backend == "phase1d5b-history-prerequisite-x86_64-v2"
    launcher_semantics = HISTORY.json.loads(
        HISTORY._SECCOMP_LAUNCHER_POLICY_BYTES
    )
    assert "exit_actions" not in launcher_semantics
    assert launcher_semantics["bootstrap_syscall_support"] == "pending_not_modeled"
    assert launcher_semantics["terminal_action"] == "parent_freeze_pidfd_kill_reap"


@pytest.mark.parametrize("residue", range(16))
def test_root_align_down_transform_accepts_every_low_nibble_residue(
    residue: int,
) -> None:
    rsp = 0x8000 + residue
    expected_rsp = ((rsp + 8) & ~0xF) - 24
    session = session_for(initial_rsp=rsp)
    session.prepare(
        call_resume(
            registers=HistoryRegisters(
                73,
                ROOT_ENTRY.virtual_address,
                rsp,
                0x9000,
            ),
        ),
    )
    session.complete(
        call_stop(
            registers=HistoryRegisters(
                73,
                STARTUP_TARGET_ABSOLUTE,
                expected_rsp,
                0x8FF8,
            ),
            ordinary_slot_address=expected_rsp,
        ),
    )


@pytest.mark.parametrize(
    "rsp, message",
    (
        ((1 << 64) - 1, "pre-alignment"),
        (1, "alignment produced"),
        (16, "post-alignment"),
    ),
)
def test_root_rsp_overflow_and_underflow_fail_before_resume(
    rsp: int,
    message: str,
) -> None:
    session = session_for(initial_rsp=rsp)
    event_before = session._event_sha256
    with pytest.raises(GapFreeHistoryError, match=message):
        session.prepare(
            call_resume(
                registers=HistoryRegisters(
                    73,
                    ROOT_ENTRY.virtual_address,
                    rsp,
                    0x9000,
                ),
            ),
        )
    assert session._steps == 0
    assert session._pending is None
    assert session._event_sha256 == event_before


def test_rsp_transform_is_one_exact_value_and_rejects_bool_alignment() -> None:
    with pytest.raises(ValueError, match="fixed.*canonical"):
        HistoryRspTransform("fixed", 0, True, -8)
    with pytest.raises(ValueError, match="exact RSP transform"):
        HistoryBlock(
            ROOT_ENTRY,
            ROOT_BYTES,
            12,
            "call_indirect",
            -24,
            fallthrough=STARTUP_RETURN,
            milestone="ordered_startup_call",
            terminator_offset=31,
        )


@pytest.mark.parametrize(
    "transform",
    (
        HistoryRspTransform.fixed(-24),
        HistoryRspTransform.align_down(
            pre_add=0,
            alignment=16,
            post_add=-24,
        ),
        HistoryRspTransform.align_down(
            pre_add=8,
            alignment=32,
            post_add=-24,
        ),
        HistoryRspTransform.align_down(
            pre_add=8,
            alignment=16,
            post_add=-16,
        ),
    ),
)
def test_policy_rejects_every_noncanonical_root_rsp_transform(
    transform: HistoryRspTransform,
) -> None:
    base = policy_for()
    with pytest.raises(ValueError, match="root entry transform"):
        remint_policy(
            base,
            blocks=replace_policy_block(
                base,
                ROOT_ENTRY,
                rsp_transform=transform,
            ),
        )


def test_recanonicalized_root_transform_mutation_stays_invalid() -> None:
    policy = policy_for()
    root = policy.block_at(ROOT_ENTRY)
    assert root is not None
    object.__setattr__(
        root,
        "rsp_transform",
        HistoryRspTransform.align_down(
            pre_add=8,
            alignment=32,
            post_add=-24,
        ),
    )
    object.__setattr__(
        policy,
        "instruction_map_sha256",
        HISTORY._instruction_map_digest(
            policy.object_paths,
            policy.object_sha256s,
            policy.object_elf_types,
            policy.blocks,
        ),
    )
    recanonicalize_policy(policy)
    with pytest.raises(GapFreeHistoryError, match="fixed fields"):
        policy.canonical_bytes()


def test_recanonicalized_nonanchor_transform_mutation_stays_invalid() -> None:
    policy = policy_for()
    bridge = policy.block_at(STARTUP_TARGET)
    assert bridge is not None
    object.__setattr__(bridge.rsp_transform, "alignment", True)
    object.__setattr__(
        policy,
        "instruction_map_sha256",
        HISTORY._instruction_map_digest(
            policy.object_paths,
            policy.object_sha256s,
            policy.object_elf_types,
            policy.blocks,
        ),
    )
    recanonicalize_policy(policy)
    with pytest.raises(GapFreeHistoryError, match="fixed fields"):
        policy.canonical_bytes()


@pytest.mark.parametrize(
    "changes",
    (
        {"terminator_offset": 30},
        {"terminator_offset": 32},
        {
            "raw_bytes": ROOT_BYTES[31:],
            "instruction_count": 1,
            "rsp_transform": HistoryRspTransform.fixed(-8),
            "terminator_offset": 0,
        },
        {"raw_bytes": ROOT_BYTES[:-1]},
    ),
)
def test_root_block_rejects_wrong_call_offsets_and_truncation(changes) -> None:
    base = policy_for()
    with pytest.raises(ValueError, match="root entry transform"):
        remint_policy(
            base,
            blocks=replace_policy_block(base, ROOT_ENTRY, **changes),
        )


def test_ordered_start_root_return_is_not_the_protected_terminal() -> None:
    base = policy_for()
    assert STARTUP_RETURN != TERMINAL
    with pytest.raises(ValueError, match="protected terminal anchors"):
        remint_policy(base, terminal=STARTUP_RETURN)


def test_protected_call_block_can_start_before_the_plan_call_rip() -> None:
    base = policy_for()
    plan = live_parent_plan()
    prelude_rip = plan.call_rip - 1
    caller_bytes = b"\xe8" + (
        prelude_rip - plan.caller_return_rip
    ).to_bytes(4, "little", signed=True)
    widened = rehashed_plan(
        plan,
        wrapper_rip=prelude_rip,
        caller_call_byte_digest=hashlib.sha256(caller_bytes).hexdigest(),
        trusted_ranges=tuple(
            (prelude_rip, end) if start == plan.wrapper_rip else (start, end)
            for start, end in plan.trusted_ranges
        ),
        code_instructions=tuple(sorted((
            *(
                replace(instruction, raw_bytes=caller_bytes)
                if instruction.address == plan.caller_call_rip
                else instruction
                for instruction in plan.code_instructions
            ),
            CodeInstruction(prelude_rip, b"\x90"),
        ))),
    )
    try:
        old_call = base.block_at(PROTECTED_CALL)
        old_caller = base.block_at(CALLER_ENTRY)
        assert old_call is not None and old_caller is not None
        prelude = HistoryLocation(0, prelude_rip)
        blocks = tuple(sorted((
            *(
                block
                for block in base.blocks
                if block.location not in {CALLER_ENTRY, PROTECTED_CALL}
            ),
            replace(
                old_caller,
                raw_bytes=caller_bytes,
                direct_target=prelude,
            ),
            HistoryBlock(
                prelude,
                b"\x90" + old_call.raw_bytes,
                2,
                "call_direct",
                HistoryRspTransform.fixed(-8),
                fallthrough=TERMINAL,
                direct_target=PROTECTED_TARGET,
                milestone="protected_target_call",
                terminator_offset=1,
            ),
        ), key=lambda block: block.location))
        live_object_policy, ordered_startup_policy = dependency_policies()
        policy = mint_gap_free_history_policy(
            live_object_policy=live_object_policy,
            ordered_startup_policy=ordered_startup_policy,
            live_parent_plan=widened,
            blocks=blocks,
            entry=ROOT_ENTRY,
            terminal=TERMINAL,
            required_milestone=prelude,
            indirect_targets=(CALLER_ENTRY, STARTUP_TARGET),
            max_events=8,
            max_attested_bytes=133,
            max_instructions=34,
        )
        assert policy.protected_call == prelude
        assert policy.block_at(prelude).terminator_offset == 1
    finally:
        widened.close()


@pytest.mark.parametrize(
    "field_name",
    ("plan_sha256", "call_rip", "target_entry_rip", "root_return_rip"),
)
def test_policy_rejects_live_parent_plan_digest_and_anchor_drift(
    field_name: str,
) -> None:
    policy = policy_for()
    plan = live_parent_plan()
    value = getattr(plan, field_name)
    object.__setattr__(plan, field_name, DIGESTS[0] if type(value) is str else value + 1)
    with pytest.raises(GapFreeHistoryError, match="binding is stale"):
        policy.canonical_bytes()


def test_terminal_ret_keeps_exact_authenticated_nonempty_outer_prefix() -> None:
    session = drive_valid()
    assert session._return_rips_bottom_to_top() == (
        STARTUP_RETURN.virtual_address,
        LIBC_HELPER_RETURN_ABSOLUTE,
        LIBC_MAIN_RETURN_ABSOLUTE,
        CALLER_RETURN.virtual_address,
    )
    seal = session.finalize(cleanup())
    assert seal.terminal_outer_return_depth == 4
    assert seal.gap_free_history is False
    assert seal.non_authoritative is True


def test_terminal_ret_rejects_persistent_return_stack_drift() -> None:
    session = session_for()
    drive_to_protected_target(session)
    session.prepare(ret_resume())

    def drift_oldest(frame):
        if frame.parent is None:
            return frame._replace(return_rip=frame.return_rip + 1)
        return frame._replace(parent=drift_oldest(frame.parent))

    session._return_stack = drift_oldest(session._return_stack)
    with pytest.raises(GapFreeHistoryError, match="policy drifted"):
        session.complete(ret_stop())


def test_protected_call_requires_current_outer_stack_slots() -> None:
    session = session_for()
    drive_to_protected_call(session)
    with pytest.raises(GapFreeHistoryError, match="logical stack tops"):
        session.prepare(
            protected_call_resume(
                ordinary_top=CALLER_RETURN.virtual_address + 1,
            ),
        )


@pytest.mark.parametrize("register_name", ("rsp", "ssp"))
def test_terminal_ret_must_restore_exact_protected_call_frame(
    register_name: str,
) -> None:
    session = session_for()
    drive_to_protected_target(session)
    current = session._registers
    drifted = HistoryRegisters(
        current.tid,
        current.rip,
        current.rsp + (8 if register_name == "rsp" else 0),
        current.ssp + (8 if register_name == "ssp" else 0),
    )
    session._registers = drifted
    with pytest.raises(GapFreeHistoryError, match="policy drifted"):
        session.prepare(
            ret_resume(
                registers=drifted,
                ordinary_slot_address=drifted.rsp,
            )
        )


def test_current_schema_rejects_nonroot_align_down_stack_transform() -> None:
    base = policy_for()
    bridge = base.block_at(STARTUP_TARGET)
    assert bridge is not None
    blocks = replace_policy_block(
        base,
        STARTUP_TARGET,
        rsp_transform=HistoryRspTransform.align_down(
            pre_add=0,
            alignment=16,
            post_add=0,
        ),
    )
    with pytest.raises(ValueError, match="only history root entry may align RSP"):
        remint_policy(base, blocks=blocks)


def test_current_schema_rejects_ret_transform_that_differs_from_plan() -> None:
    base = policy_for()
    with pytest.raises(ValueError, match="mandatory anchor binding"):
        remint_policy(
            base,
            blocks=replace_policy_block(
                base,
                PROTECTED_TARGET,
                rsp_transform=HistoryRspTransform.fixed(0),
            ),
        )


def test_return_stack_and_register_rewind_is_rejected_before_duplicate_call() -> None:
    session = session_for(
        policy_for(max_events=8, max_bytes=137, max_instructions=34),
    )
    drive_to_protected_target(session)
    assert session._return_stack is not None
    session._return_stack = session._return_stack.parent
    repeated_registers = HistoryRegisters(
        73,
        PROTECTED_CALL.virtual_address,
        0x7FD0,
        0x8FE0,
    )
    session._registers = repeated_registers
    with pytest.raises(GapFreeHistoryError, match="policy drifted"):
        session.prepare(
            protected_call_resume(
                ordinal=7,
                registers=repeated_registers,
            ),
        )


def test_policy_derives_object_table_from_exact_dependency_capabilities() -> None:
    base = policy_for()
    assert base.object_paths == tuple(
        item.canonical_path for item in _REFERENCE_LIVE_POLICY.manifest.objects
    )
    assert base.object_sha256s == tuple(
        item.sha256 for item in _REFERENCE_LIVE_POLICY.manifest.objects
    )

    live_object_policy, ordered_startup_policy = dependency_policies()
    object.__setattr__(live_object_policy, "policy_sha256", DIGESTS[0])
    with pytest.raises(LiveObjectPolicyError, match="digest"):
        mint_gap_free_history_policy(
            live_object_policy=live_object_policy,
            ordered_startup_policy=ordered_startup_policy,
            live_parent_plan=live_parent_plan(),
            blocks=base.blocks,
            entry=ROOT_ENTRY,
            terminal=TERMINAL,
            required_milestone=PROTECTED_CALL,
        )


def test_policy_rejects_wrong_fallthrough_and_overlapping_blocks() -> None:
    live_object_policy, ordered_startup_policy = dependency_policies()
    wrong_location = HistoryLocation(_LIBC_INDEX, STARTUP_TARGET.virtual_address + 0x10)
    wrong = HistoryBlock(
        wrong_location,
        b"\xe8\xfb\x0f\x00\x00",
        1,
        "call_direct",
        HistoryRspTransform.fixed(-8),
        fallthrough=STARTUP_TARGET,
        direct_target=STARTUP_TARGET,
        milestone="call",
    )
    base = policy_for()
    with pytest.raises(ValueError, match="fallthrough"):
        remint_policy(
            base,
            blocks=tuple(sorted((*base.blocks, wrong), key=lambda item: item.location)),
        )

    overlap = HistoryBlock(
        HistoryLocation(0, TERMINAL.virtual_address - 1),
        b"\xc3",
        1,
        "ret",
        HistoryRspTransform.fixed(8),
        milestone="overlap",
    )
    with pytest.raises(ValueError, match="overlap"):
        remint_policy(
            base,
            blocks=tuple(sorted((*base.blocks, overlap), key=lambda item: item.location)),
        )


def test_policy_recomputes_instruction_map_and_et_exec_bias_is_fixed() -> None:
    policy = policy_for()
    object.__setattr__(policy, "instruction_map_sha256", DIGESTS[0])
    with pytest.raises(GapFreeHistoryError, match="fixed fields"):
        policy.canonical_bytes()

    with pytest.raises(ValueError, match="ET_EXEC"):
        biased = list(load_biases())
        biased[0] = 0x1000
        GapFreeHistorySession(
            policy_for(),
            tid=73,
            load_biases=tuple(biased),
            initial_registers=HistoryRegisters(73, 0x2000, 0x8000, 0x9000),
            **BASELINE,
        )


def test_session_rejects_bias_that_overflows_mandatory_return() -> None:
    biased = list(load_biases())
    biased[_LIBC_INDEX] = (
        (1 << 64) - 1 - LIBC_HELPER_RETURN.virtual_address + 1
    )

    with pytest.raises(ValueError, match="load bias exceeds uint64"):
        GapFreeHistorySession(
            policy_for(),
            tid=73,
            load_biases=tuple(biased),
            initial_registers=HistoryRegisters(
                73,
                ROOT_ENTRY.virtual_address,
                0x8000,
                0x9000,
            ),
            **BASELINE,
        )


@pytest.mark.parametrize(
    "field_name, value",
    (
        ("ptrace_option_mask", 0),
        ("syscall_policy", "allow_all"),
        ("signal_policy", "allow_all"),
        ("non_authoritative", False),
        ("declarative_instruction_map", False),
        ("_provenance", object()),
    ),
)
def test_policy_canonicalization_rejects_mutated_fixed_fields(
    field_name: str,
    value: object,
) -> None:
    policy = policy_for()
    object.__setattr__(policy, field_name, value)
    with pytest.raises(GapFreeHistoryError, match="fixed fields"):
        policy.canonical_bytes()


def test_instruction_map_cap_is_checked_incrementally(monkeypatch) -> None:
    monkeypatch.setattr(HISTORY, "MAX_POLICY_BYTES", 128)
    with pytest.raises(ValueError, match="instruction map.*hard byte"):
        policy_for()


@pytest.mark.parametrize(
    "raw",
    (
        b"\xf3\x0f\xae\xe8",  # INCSSPD (/5)
        b"\xf3\x48\x0f\xae\xe8",  # INCSSPQ (/5 with REX.W)
        b"\xf3\x48\x0f\x1e\xc8",  # RDSSPQ (/1 with REX.W)
        b"\xf3\x0f\x01\x2d\x00\x00\x00\x00",  # RSTORSSP family
        b"\x0f\x38\xf6\x00",  # WRSS family
        b"\x48\x0f\x38\xf6\x00",  # WRSSQ with REX.W
        b"\x66\x0f\x38\xf5\x00",  # WRUSS family
        b"\x66\x48\x0f\x38\xf5\x03",  # WRUSSQ with REX.W
        b"\xf3\x66\x0f\xae\xe8",  # INCSSP with redundant operand prefix
        b"\xf3\x67\x0f\x01\xe8",  # RSTORSSP with address prefix
        b"\xf3\x67\x0f\x1e\xc8",  # RDSSP with address prefix
        b"\x66\x67\x0f\x38\xf5\x00",  # WRUSS with two legacy prefixes
        b"\xf3\x40\x48\x0f\xae\xe8",  # INCSSP with redundant REX
    ),
)
def test_policy_rejects_raw_shadow_stack_control(raw: bytes) -> None:
    with pytest.raises(ValueError, match="shadow-stack control"):
        HistoryBlock(
            ROOT_ENTRY,
            raw,
            1,
            "jump_direct",
            HistoryRspTransform.fixed(0),
            direct_target=STARTUP_TARGET,
        )


def test_policy_rejects_syscall_blocks_and_external_successors() -> None:
    live_object_policy, ordered_startup_policy = dependency_policies()
    base = policy_for()
    syscall_location = HistoryLocation(0, TERMINAL.virtual_address + 0x10)
    syscall = HistoryBlock(
        syscall_location,
        b"\x0f\x05",
        1,
        "syscall",
        HistoryRspTransform.fixed(0),
        fallthrough=TERMINAL,
        milestone="forbidden_syscall",
    )
    with pytest.raises(ValueError, match="reject-all.*syscall"):
        remint_policy(
            base,
            blocks=tuple(sorted((*base.blocks, syscall), key=lambda item: item.location)),
        )

    outside = HistoryLocation(0, 0x3000)
    bad_location = HistoryLocation(0, TERMINAL.virtual_address + 0x20)
    bad = HistoryBlock(
        bad_location,
        b"\xeb\x00",
        1,
        "jump_direct",
        HistoryRspTransform.fixed(0),
        direct_target=outside,
        milestone="outside_jump",
    )
    with pytest.raises(ValueError, match="successor"):
        remint_policy(
            base,
            blocks=tuple(sorted((*base.blocks, bad), key=lambda item: item.location)),
        )


def test_startup_call_cannot_use_another_global_indirect_target() -> None:
    alternate = HistoryLocation(_LIBC_INDEX, STARTUP_TARGET.virtual_address + 0x10)
    base = policy_for()
    alternate_block = HistoryBlock(
        alternate,
        b"\xc3",
        1,
        "ret",
        HistoryRspTransform.fixed(8),
        milestone="alternate_return",
    )
    with pytest.raises(ValueError, match="exact dependencies"):
        remint_policy(
            base,
            blocks=tuple(sorted(
                (*base.blocks, alternate_block),
                key=lambda item: item.location,
            )),
            indirect_targets=(CALLER_ENTRY, STARTUP_TARGET, alternate),
        )


def test_policy_rejects_blocks_outside_file_backed_executable_spans() -> None:
    live_object_policy, ordered_startup_policy = dependency_policies()
    base = policy_for()
    segment = live_object_policy.manifest.objects[1].executable_segments[-1]
    outside = HistoryBlock(
        HistoryLocation(1, segment.virtual_address + segment.file_size),
        b"\xeb\x00",
        1,
        "jump_direct",
        HistoryRspTransform.fixed(0),
        direct_target=STARTUP_TARGET,
        milestone="outside_executable_span",
    )
    with pytest.raises(ValueError, match="outside.*executable span"):
        remint_policy(
            base,
            blocks=tuple(sorted((*base.blocks, outside), key=lambda item: item.location)),
        )


@pytest.mark.parametrize("edge_kind", ("jump_direct", "conditional"))
def test_terminal_continuation_cannot_be_reached_by_jump(edge_kind: str) -> None:
    live_object_policy, ordered_startup_policy = dependency_policies()
    base = policy_for()
    location = HistoryLocation(0, TERMINAL.virtual_address + 0x30)
    kwargs = {"direct_target": TERMINAL}
    extra_blocks: tuple[HistoryBlock, ...] = ()
    if edge_kind == "conditional":
        fallthrough = HistoryLocation(0, location.virtual_address + 2)
        kwargs = {"direct_target": TERMINAL, "fallthrough": fallthrough}
        extra_blocks = (
            HistoryBlock(
                fallthrough,
                b"\xc3",
                1,
                "ret",
                HistoryRspTransform.fixed(8),
                milestone="conditional_fallthrough",
            ),
        )
    block = HistoryBlock(
        location,
        b"\x75\x00" if edge_kind == "conditional" else b"\xeb\x03",
        1,
        edge_kind,
        HistoryRspTransform.fixed(0),
        milestone="forbidden_terminal_jump",
        **kwargs,
    )
    with pytest.raises(ValueError, match="reserved for its anchored CALL"):
        remint_policy(
            base,
            blocks=tuple(sorted(
                (*base.blocks, block, *extra_blocks),
                key=lambda item: item.location,
            )),
        )


@pytest.mark.parametrize(
    "resume, message",
    (
        (call_resume(ordinal=1), "ordinal"),
        (call_resume(live_bytes=b"\x90" * 5), "live bytes"),
        (call_resume(registers=HistoryRegisters(73, 0x1001, 0x8000, 0x9000)), "registers"),
        (call_resume(executable_map_sha256=hashlib.sha256(b"drift").hexdigest()), "seal drifted"),
        (call_resume(task_set_sha256=hashlib.sha256(b"two-tids").hexdigest()), "seal drifted"),
        (call_resume(fd_set_sha256=hashlib.sha256(b"proc-mem").hexdigest()), "seal drifted"),
    ),
)
def test_pre_resume_faults_poison_before_a_resume(resume: HistoryResume, message: str) -> None:
    session = session_for()
    with pytest.raises(GapFreeHistoryError, match=message):
        session.prepare(resume)
    with pytest.raises(GapFreeHistoryError, match="closed"):
        session.prepare(call_resume())


def test_second_resume_and_stop_without_resume_close_the_session() -> None:
    session = session_for()
    session.prepare(call_resume())
    with pytest.raises(GapFreeHistoryError, match="outstanding"):
        session.prepare(call_resume())

    session = session_for()
    with pytest.raises(GapFreeHistoryError, match="lacks an outstanding"):
        session.complete(call_stop())


@pytest.mark.parametrize(
    "field_name, value",
    (
        ("request", 7),
        ("request", 33.0),
        ("signal_number", 9),
        ("signal_number", 0.0),
    ),
)
def test_mutated_resume_controls_are_revalidated_before_prepare(
    field_name: str,
    value: int | float,
) -> None:
    resume = call_resume()
    object.__setattr__(resume, field_name, value)
    session = session_for()
    with pytest.raises(GapFreeHistoryError, match="resume record is stale"):
        session.prepare(resume)


@pytest.mark.parametrize(
    "field_name, value",
    (("request", 33.0), ("signal_number", 0.0)),
)
def test_resume_constructor_rejects_float_ptrace_controls(
    field_name: str,
    value: float,
) -> None:
    with pytest.raises(ValueError, match="signal-free SINGLEBLOCK"):
        replace(call_resume(), **{field_name: value})


def test_pending_resume_uses_owned_snapshot_after_external_mutation() -> None:
    resume = call_resume()
    session = session_for()
    session.prepare(resume)
    owned = session._pending
    object.__setattr__(resume, "ordinary_top", 1)
    assert session._pending is owned
    assert session._pending.ordinary_top == 0
    session.complete(call_stop())
    assert session._steps == 1


@pytest.mark.parametrize(
    "changes",
    (
        {"wait_status": 0},
        {"stop_class": "signal_delivery"},
        {"stop_signal": 11},
        {"ptrace_event": 7},
        {"si_code": 1},
        {"si_pid": 73},
        {"event_msg": 74, "topology_tid": 74},
        {"syscall_op": 3, "syscall_number": 10},
        {"exit_code": 1},
    ),
)
def test_signal_seccomp_topology_exit_and_unknown_stops_are_terminal(changes) -> None:
    session = session_for()
    session.prepare(call_resume())
    with pytest.raises(GapFreeHistoryError, match="neutral TRAP_TRACE"):
        session.complete(call_stop(**changes))
    with pytest.raises(GapFreeHistoryError, match="closed"):
        session.prepare(call_resume())


@pytest.mark.parametrize(
    "stop, message",
    (
        (
            call_stop(
                registers=HistoryRegisters(
                    74,
                    STARTUP_TARGET_ABSOLUTE,
                    0x7FE8,
                    0x8FF8,
                ),
            ),
            "outstanding",
        ),
        (
            call_stop(
                registers=HistoryRegisters(
                    73,
                    STARTUP_TARGET_ABSOLUTE + 1,
                    0x7FE8,
                    0x8FF8,
                ),
            ),
            "skipped pinned libc startup",
        ),
        (
            call_stop(
                registers=HistoryRegisters(
                    73,
                    STARTUP_TARGET_ABSOLUTE,
                    0x7FE0,
                    0x8FF8,
                ),
            ),
            "RSP transition",
        ),
        (
            call_stop(
                registers=HistoryRegisters(
                    73,
                    STARTUP_TARGET_ABSOLUTE,
                    0x7FE8,
                    0x8FF0,
                ),
            ),
            "SSP transition",
        ),
        (
            call_stop(ordinary_top=STARTUP_RETURN.virtual_address + 1),
            "return slots",
        ),
        (call_stop(snapshot_sha256=hashlib.sha256(b"new-snapshot").hexdigest()), "seal drifted"),
    ),
)
def test_post_stop_target_stack_slot_and_seal_faults_close(
    stop: HistoryStop,
    message: str,
) -> None:
    session = session_for()
    session.prepare(call_resume())
    with pytest.raises(GapFreeHistoryError, match=message):
        session.complete(stop)


def test_ret_requires_exact_modeled_ordinary_and_shadow_slots() -> None:
    session = session_for()
    drive_to_protected_target(session)
    with pytest.raises(GapFreeHistoryError, match="logical stack tops"):
        session.prepare(ret_resume(shadow_top=TERMINAL.virtual_address + 1))


def test_ret_rejects_continuation_jump_and_unexplained_ssp_change() -> None:
    session = session_for()
    drive_to_protected_target(session)
    session.prepare(ret_resume())
    with pytest.raises(GapFreeHistoryError, match="RET does not consume"):
        session.complete(
            ret_stop(
                registers=HistoryRegisters(
                    73,
                    TERMINAL.virtual_address + 1,
                    0x7FD0,
                    0x8FE0,
                ),
            ),
        )

    session = session_for()
    drive_to_protected_target(session)
    session.prepare(ret_resume())
    with pytest.raises(GapFreeHistoryError, match="RET does not consume"):
        session.complete(
            ret_stop(
                registers=HistoryRegisters(
                    73,
                    TERMINAL.virtual_address,
                    0x7FD0,
                    0x8FE8,
                ),
            ),
        )


def test_budgets_are_precharged_and_exact_caps_pass() -> None:
    policy = policy_for(max_events=8, max_bytes=132, max_instructions=33)
    seal = drive_valid(policy).finalize(cleanup())
    assert seal.events == 8

    for policy in (
        policy_for(max_events=7, max_bytes=132, max_instructions=33),
        policy_for(max_events=8, max_bytes=131, max_instructions=33),
        policy_for(max_events=8, max_bytes=132, max_instructions=32),
    ):
        session = session_for(policy)
        drive_to_protected_target(session)
        with pytest.raises(GapFreeHistoryError, match="budget exhausted"):
            session.prepare(ret_resume())


@pytest.mark.parametrize("phase", ("prepare", "complete", "finalize"))
def test_session_owned_block_snapshot_ignores_public_block_drift(
    phase: str,
) -> None:
    policy = policy_for()
    session = session_for(policy)
    if phase in {"complete", "finalize"}:
        session.prepare(call_resume())
    if phase == "finalize":
        session = drive_valid(policy)
    object.__setattr__(
        policy.blocks[0],
        "rsp_transform",
        HistoryRspTransform.fixed(-16),
    )
    if phase == "prepare":
        session.prepare(call_resume())
        session.complete(call_stop())
    elif phase == "complete":
        session.complete(call_stop())
    else:
        assert session.finalize(cleanup()).events == 8


def test_session_canonicalizes_two_sided_then_uses_constant_time_source_seal(
    monkeypatch,
) -> None:
    policy = policy_for()
    original = GapFreeHistoryPolicy.canonical_bytes
    calls = 0

    def counted(value):
        nonlocal calls
        calls += 1
        return original(value)

    monkeypatch.setattr(GapFreeHistoryPolicy, "canonical_bytes", counted)
    session = session_for(policy)
    assert calls == 3

    object.__setattr__(
        policy.blocks[0],
        "rsp_transform",
        HistoryRspTransform.fixed(-16),
    )
    object.__setattr__(
        policy,
        "entry",
        HistoryLocation(0, ROOT_ENTRY.virtual_address + 1),
    )
    object.__setattr__(
        policy,
        "terminal",
        HistoryLocation(0, TERMINAL.virtual_address + 1),
    )
    object.__setattr__(policy, "required_outer_returns", ())
    object.__setattr__(policy, "max_events", 1)

    def poisoned(_value):
        raise AssertionError("session event path recanonicalized the public policy")

    monkeypatch.setattr(GapFreeHistoryPolicy, "canonical_bytes", poisoned)
    with pytest.raises(GapFreeHistoryError, match="policy drifted"):
        session.prepare(call_resume())
    assert calls == 3


def test_session_rejects_clone_window_instruction_map_drift(monkeypatch) -> None:
    policy = policy_for()
    original_clone = HISTORY._clone_history_block

    def forged_clone(block):
        cloned = original_clone(block)
        if block.location != PROTECTED_TARGET:
            return cloned
        object.__setattr__(cloned, "raw_bytes", b"\x90")
        object.__setattr__(
            cloned,
            "byte_sha256",
            hashlib.sha256(b"\x90").hexdigest(),
        )
        return cloned

    monkeypatch.setattr(HISTORY, "_clone_history_block", forged_clone)
    with pytest.raises(ValueError, match="snapshot differs from minted policy"):
        session_for(policy)


def test_session_rejects_transient_clone_window_policy_drift(monkeypatch) -> None:
    policy = policy_for()
    original_clone = HISTORY._clone_history_block
    target = next(
        block for block in policy.blocks if block.location == PROTECTED_TARGET
    )
    original_raw = target.raw_bytes
    original_digest = target.byte_sha256
    calls = 0

    def transient_clone(block):
        nonlocal calls
        if block.location != PROTECTED_TARGET:
            return original_clone(block)
        calls += 1
        if calls != 2:
            return original_clone(block)
        object.__setattr__(block, "raw_bytes", b"\x90")
        object.__setattr__(
            block,
            "byte_sha256",
            hashlib.sha256(b"\x90").hexdigest(),
        )
        try:
            return original_clone(block)
        finally:
            object.__setattr__(block, "raw_bytes", original_raw)
            object.__setattr__(block, "byte_sha256", original_digest)

    monkeypatch.setattr(HISTORY, "_clone_history_block", transient_clone)
    with pytest.raises(ValueError, match="snapshot differs from minted policy"):
        session_for(policy)
    assert calls >= 2


@pytest.mark.parametrize("phase", ("prepare", "complete", "finalize"))
def test_recanonicalized_policy_drift_cannot_change_session_contract(
    phase: str,
) -> None:
    policy = policy_for()
    session = session_for(policy)
    if phase in {"complete", "finalize"}:
        session.prepare(call_resume())
    if phase == "finalize":
        session = drive_valid(policy)
    object.__setattr__(policy, "max_events", 3)
    recanonicalize_policy(policy)
    with pytest.raises(GapFreeHistoryError, match="fixed fields"):
        policy.canonical_bytes()
    with pytest.raises(GapFreeHistoryError, match="policy drifted"):
        if phase == "prepare":
            session.prepare(call_resume())
        elif phase == "complete":
            session.complete(call_stop())
        else:
            session.finalize(cleanup())


def test_event_chain_binds_every_object_load_bias() -> None:
    first_biases = load_biases()
    second_biases = list(first_biases)
    second_biases[1] += 0x1000

    def finish(biases: tuple[int, ...]) -> GapFreeHistoryContractResult:
        policy = policy_for()
        session = GapFreeHistorySession(
            policy,
            tid=73,
            load_biases=biases,
            initial_registers=HistoryRegisters(
                73,
                ROOT_ENTRY.virtual_address,
                0x8000,
                0x9000,
            ),
            **BASELINE,
        )
        drive_to_protected_target(session)
        session.prepare(ret_resume())
        session.complete(ret_stop())
        return session.finalize(cleanup())

    first = finish(first_biases)
    second = finish(tuple(second_biases))
    assert first.final_event_sha256 != second.final_event_sha256


def test_all_code_locations_are_checked_for_load_bias_overflow() -> None:
    biases = list(load_biases())
    biases[_LIBC_INDEX] = (1 << 64) - 1
    with pytest.raises(ValueError, match="load bias exceeds uint64"):
        GapFreeHistorySession(
            policy_for(),
            tid=73,
            load_biases=tuple(biases),
            initial_registers=HistoryRegisters(
                73,
                ROOT_ENTRY.virtual_address,
                0x8000,
                0x9000,
            ),
            **BASELINE,
        )


def test_finalize_requires_no_pending_exact_terminal_and_zero_residue() -> None:
    session = session_for()
    session.prepare(call_resume())
    with pytest.raises(GapFreeHistoryError, match="outstanding"):
        session.finalize(cleanup())

    for changes in (
        {"pidfd_kill": False},
        {"reaped": False},
        {"proc_absent": False},
        {"container_absent": False},
        {"live_tracees": 1},
    ):
        session = drive_valid()
        with pytest.raises(GapFreeHistoryError, match="zero residue"):
            session.finalize(cleanup(**changes))

    stale = cleanup()
    object.__setattr__(stale, "pidfd_kill", 1)
    with pytest.raises(GapFreeHistoryError, match="cleanup record is stale"):
        drive_valid().finalize(stale)


def test_completed_stop_registers_are_copied_into_session_state() -> None:
    stop = call_stop()
    session = session_for()
    session.prepare(call_resume())
    session.complete(stop)
    object.__setattr__(stop.registers, "rip", STARTUP_TARGET_ABSOLUTE + 1)
    session.prepare(bridge_resume())
    session.complete(bridge_stop())
    session.prepare(helper_call_resume())
    session.complete(helper_call_stop())
    session.prepare(helper_target_resume())
    session.complete(helper_target_stop())
    session.prepare(main_call_resume())
    session.complete(main_call_stop())
    session.prepare(caller_call_resume())
    session.complete(caller_call_stop())
    session.prepare(protected_call_resume())
    session.complete(protected_call_stop())
    session.prepare(ret_resume())
    session.complete(ret_stop())
    assert session.finalize(cleanup()).events == 8


def test_policy_and_result_cannot_be_publicly_constructed_or_pickled() -> None:
    policy = policy_for()
    seal = drive_valid(policy).finalize(cleanup())
    with pytest.raises(TypeError):
        GapFreeHistoryPolicy(object())
    with pytest.raises(TypeError, match="minted"):
        GapFreeHistoryContractResult(
            object(),
            policy_sha256=DIGESTS[0],
            final_event_sha256=DIGESTS[1],
            events=1,
            attested_bytes=1,
            instructions=1,
            calls=1,
            returns=1,
            milestone_ordinal=0,
            terminal_return_ordinal=0,
            terminal_outer_return_depth=1,
        )
    with pytest.raises(TypeError, match="serialized"):
        pickle.dumps(policy)
    with pytest.raises(TypeError, match="serialized"):
        pickle.dumps(seal)


def test_plan_constants_pin_full_topology_and_seccomp_stop_surface() -> None:
    assert PTRACE_OPTION_MASK & 0x1       # TRACESYSGOOD
    assert PTRACE_OPTION_MASK & 0x2       # TRACEFORK
    assert PTRACE_OPTION_MASK & 0x4       # TRACEVFORK
    assert PTRACE_OPTION_MASK & 0x8       # TRACECLONE
    assert PTRACE_OPTION_MASK & 0x10      # TRACEEXEC
    assert PTRACE_OPTION_MASK & 0x20      # TRACEVFORKDONE
    assert PTRACE_OPTION_MASK & 0x40      # TRACEEXIT
    assert PTRACE_OPTION_MASK & 0x80      # TRACESECCOMP
    assert PTRACE_OPTION_MASK & 0x100000  # EXITKILL
    assert TRAP_TRACE_WAIT_STATUS == 0x057F


@pytest.mark.parametrize(
    "field_name",
    (
        "object_paths",
        "object_sha256s",
        "object_elf_types",
        "blocks",
        "required_outer_returns",
        "indirect_targets",
        "candidate_locations",
        "candidate_indirect_targets",
    ),
)
def test_policy_rejects_equal_list_for_every_tuple_container(
    field_name: str,
) -> None:
    policy = policy_for()
    object.__setattr__(policy, field_name, list(getattr(policy, field_name)))
    with pytest.raises(GapFreeHistoryError, match="containers"):
        policy.canonical_bytes()


@pytest.mark.parametrize(
    "field_name",
    (
        "candidate_max_steps",
        "candidate_max_attested_bytes",
        "candidate_max_instructions",
    ),
)
def test_policy_rejects_mutated_candidate_budget(field_name: str) -> None:
    policy = policy_for()
    object.__setattr__(policy, field_name, 0)
    with pytest.raises(GapFreeHistoryError, match="containers or capacities"):
        policy.canonical_bytes()


@pytest.mark.parametrize(
    "field_name",
    (
        "trusted_ranges",
        "executable_segments",
        "code_instructions",
        "indirect_target_rips",
        "blocks",
    ),
)
def test_policy_rejects_equal_list_in_bound_live_parent_plan(
    field_name: str,
) -> None:
    policy = policy_for()
    plan = live_parent_plan()
    original = getattr(plan, field_name)
    object.__setattr__(plan, field_name, list(original))
    try:
        with pytest.raises(GapFreeHistoryError, match="plan binding is stale"):
            policy.canonical_bytes()
    finally:
        object.__setattr__(plan, field_name, original)


def _candidate_block_digest(plan, start: int, end: int) -> str:
    return hashlib.sha256(
        (
            f"cmodels-trace-block-v2:{plan.manifest_sha256}:"
            f"{start:x}:{end:x}"
        ).encode("ascii")
    ).hexdigest()


def _two_block_candidate_plan(*, edge_kind: str, max_steps: int | None = None):
    plan = live_parent_plan()
    entry = plan.target_entry_rip
    ret_rip = entry + 2
    entry_bytes = b"\xff\xe0" if edge_kind == "jump_indirect" else b"\xeb\x00"
    entry_block = HISTORY.TraceBlock(
        entry,
        ret_rip,
        edge_kind,
        None,
        ret_rip if edge_kind == "jump_direct" else None,
        0,
        1,
        _candidate_block_digest(plan, entry, ret_rip),
    )
    ret_block = HISTORY.TraceBlock(
        ret_rip,
        ret_rip + 1,
        "ret",
        None,
        None,
        8,
        1,
        _candidate_block_digest(plan, ret_rip, ret_rip + 1),
    )
    old_target = plan.block_at(entry)
    assert old_target is not None
    code_instructions = tuple(sorted((
        *(
            instruction
            for instruction in plan.code_instructions
            if not old_target.start_rip
            <= instruction.address
            < old_target.end_rip
        ),
        CodeInstruction(entry, entry_bytes),
        CodeInstruction(ret_rip, b"\xc3"),
    )))
    indirect_target_rips = plan.indirect_target_rips
    if edge_kind == "jump_indirect":
        indirect_target_rips = tuple(sorted({*indirect_target_rips, ret_rip}))
    return rehashed_plan(
        plan,
        blocks=tuple(sorted((
            *(block for block in plan.blocks if block.start_rip != entry),
            entry_block,
            ret_block,
        ), key=lambda block: block.start_rip)),
        code_instructions=code_instructions,
        indirect_target_rips=indirect_target_rips,
        max_steps=plan.max_steps if max_steps is None else max_steps,
    )


def _policy_for_two_block_candidate(plan, *, edge_kind: str):
    base = policy_for()
    entry = PROTECTED_TARGET
    ret_location = HistoryLocation(0, entry.virtual_address + 2)
    blocks = tuple(sorted((
        *(block for block in base.blocks if block.location != entry),
        HistoryBlock(
            entry,
            b"\xff\xe0" if edge_kind == "jump_indirect" else b"\xeb\x00",
            1,
            edge_kind,
            HistoryRspTransform.fixed(0),
            direct_target=(
                ret_location if edge_kind == "jump_direct" else None
            ),
            milestone="candidate_entry",
        ),
        HistoryBlock(
            ret_location,
            b"\xc3",
            1,
            "ret",
            HistoryRspTransform.fixed(8),
            milestone="authenticated_target_return",
        ),
    ), key=lambda block: block.location))
    live_object_policy, ordered_startup_policy = dependency_policies()
    indirect_targets = tuple(sorted({
        CALLER_ENTRY,
        STARTUP_TARGET,
        *(
            HistoryLocation(0, rip)
            for rip in plan.indirect_target_rips
        ),
    }))
    return mint_gap_free_history_policy(
        live_object_policy=live_object_policy,
        ordered_startup_policy=ordered_startup_policy,
        live_parent_plan=plan,
        blocks=blocks,
        entry=ROOT_ENTRY,
        terminal=TERMINAL,
        required_milestone=PROTECTED_CALL,
        indirect_targets=indirect_targets,
        max_events=9,
        max_attested_bytes=sum(len(block.raw_bytes) for block in blocks),
        max_instructions=sum(block.instruction_count for block in blocks),
    )


def _candidate_jump_resume(registers: HistoryRegisters, raw_bytes: bytes) -> HistoryResume:
    return HistoryResume(
        7,
        registers,
        PROTECTED_TARGET,
        raw_bytes,
        ordinary_top=TERMINAL.virtual_address,
        shadow_top=TERMINAL.virtual_address,
        **BASELINE,
    )


def _candidate_jump_stop(registers: HistoryRegisters) -> HistoryStop:
    return HistoryStop(
        7,
        registers,
        ordinary_top=TERMINAL.virtual_address,
        shadow_top=TERMINAL.virtual_address,
        **BASELINE,
    )


def test_live_parent_budget_counts_only_candidate_transcript() -> None:
    plan = _two_block_candidate_plan(edge_kind="jump_direct", max_steps=1)
    try:
        policy = _policy_for_two_block_candidate(plan, edge_kind="jump_direct")
        session = session_for(policy)
        drive_to_protected_target(session)
        assert session._steps == 7
        assert (
            session._candidate_steps,
            session._candidate_bytes,
            session._candidate_instructions,
        ) == (0, 0, 0)

        registers = HistoryRegisters(*session._registers)
        session.prepare(_candidate_jump_resume(registers, b"\xeb\x00"))
        ret_registers = HistoryRegisters(
            73,
            PROTECTED_TARGET.virtual_address + 2,
            registers.rsp,
            registers.ssp,
        )
        session.complete(_candidate_jump_stop(ret_registers))
        assert session._steps == 8
        assert (
            session._candidate_steps,
            session._candidate_bytes,
            session._candidate_instructions,
        ) == (1, 2, 1)
        with pytest.raises(AttributeError):
            session._candidate_max_steps = 2
        with pytest.raises(AttributeError):
            object.__setattr__(
                session._policy_snapshot,
                "candidate_max_steps",
                2,
            )

        with pytest.raises(GapFreeHistoryError, match="candidate trace"):
            session.prepare(
                HistoryResume(
                    8,
                    ret_registers,
                    HistoryLocation(0, PROTECTED_TARGET.virtual_address + 2),
                    b"\xc3",
                    ordinary_slot_address=ret_registers.rsp,
                    ordinary_top=TERMINAL.virtual_address,
                    shadow_top=TERMINAL.virtual_address,
                    **BASELINE,
                ),
            )
    finally:
        plan.close()


def test_history_session_rejects_equality_spoof_candidate_budget() -> None:
    class EqualitySpoofInt(int):
        def __eq__(self, _other: object) -> bool:
            return True

        def __ne__(self, _other: object) -> bool:
            return False

        __hash__ = int.__hash__

    plan = _two_block_candidate_plan(edge_kind="jump_direct", max_steps=1)
    try:
        policy = _policy_for_two_block_candidate(plan, edge_kind="jump_direct")
        session = session_for(policy)
        drive_to_protected_target(session)
        registers = HistoryRegisters(*session._registers)
        session.prepare(_candidate_jump_resume(registers, b"\xeb\x00"))
        ret_registers = HistoryRegisters(
            73,
            PROTECTED_TARGET.virtual_address + 2,
            registers.rsp,
            registers.ssp,
        )
        session.complete(_candidate_jump_stop(ret_registers))

        forged = session._policy_snapshot._replace(
            candidate_max_steps=EqualitySpoofInt(2),
        )
        session._policy_snapshot = forged
        session._policy_snapshot_identity = forged
        assert (
            HISTORY._history_policy_snapshot_seal(forged)
            == session._policy_snapshot_seal
        )

        with pytest.raises(GapFreeHistoryError, match="policy drifted"):
            session.prepare(
                HistoryResume(
                    8,
                    ret_registers,
                    HistoryLocation(0, PROTECTED_TARGET.virtual_address + 2),
                    b"\xc3",
                    ordinary_slot_address=ret_registers.rsp,
                    ordinary_top=TERMINAL.virtual_address,
                    shadow_top=TERMINAL.virtual_address,
                    **BASELINE,
                ),
            )
        assert session._closed is True
    finally:
        plan.close()


@pytest.mark.parametrize(
    "forbidden_target",
    (STARTUP_TARGET_ABSOLUTE, CALLER_ENTRY.virtual_address),
)
def test_candidate_indirect_edge_cannot_use_startup_or_main_anchor(
    forbidden_target: int,
) -> None:
    plan = _two_block_candidate_plan(edge_kind="jump_indirect")
    try:
        policy = _policy_for_two_block_candidate(plan, edge_kind="jump_indirect")
        session = session_for(policy)
        drive_to_protected_target(session)
        registers = HistoryRegisters(*session._registers)
        session.prepare(_candidate_jump_resume(registers, b"\xff\xe0"))
        with pytest.raises(GapFreeHistoryError, match="outside policy"):
            session.complete(
                _candidate_jump_stop(
                    HistoryRegisters(
                        73,
                        forbidden_target,
                        registers.rsp,
                        registers.ssp,
                    ),
                ),
            )
    finally:
        plan.close()


def test_nonret_candidate_entry_reaches_exact_candidate_ret_terminal() -> None:
    plan = _two_block_candidate_plan(edge_kind="jump_direct")
    try:
        policy = _policy_for_two_block_candidate(plan, edge_kind="jump_direct")
        session = session_for(policy)
        drive_to_protected_target(session)
        registers = HistoryRegisters(*session._registers)
        session.prepare(_candidate_jump_resume(registers, b"\xeb\x00"))
        ret_registers = HistoryRegisters(
            73,
            PROTECTED_TARGET.virtual_address + 2,
            registers.rsp,
            registers.ssp,
        )
        session.complete(_candidate_jump_stop(ret_registers))
        session.prepare(
            HistoryResume(
                8,
                ret_registers,
                HistoryLocation(0, PROTECTED_TARGET.virtual_address + 2),
                b"\xc3",
                ordinary_slot_address=ret_registers.rsp,
                ordinary_top=TERMINAL.virtual_address,
                shadow_top=TERMINAL.virtual_address,
                **BASELINE,
            ),
        )
        session.complete(
            HistoryStop(
                8,
                HistoryRegisters(
                    73,
                    TERMINAL.virtual_address,
                    ret_registers.rsp + 8,
                    ret_registers.ssp + 8,
                ),
                ordinary_top=CALLER_RETURN.virtual_address,
                shadow_top=CALLER_RETURN.virtual_address,
                **BASELINE,
            ),
        )
        seal = session.finalize(cleanup())
        assert seal.events == 9
        assert seal.terminal_return_ordinal == 8
    finally:
        plan.close()


def test_nonstandard_framed_call_deltas_complete_full_transcript() -> None:
    base = policy_for()
    blocks = replace_policy_block(
        base,
        CALLER_ENTRY,
        rsp_transform=HistoryRspTransform.fixed(-16),
    )
    blocks = tuple(
        replace(
            block,
            rsp_transform=HistoryRspTransform.fixed(-24),
        )
        if block.location == PROTECTED_CALL
        else block
        for block in blocks
    )
    policy = remint_policy(base, blocks=blocks)
    session = session_for(policy)
    session.prepare(call_resume())
    session.complete(call_stop())
    session.prepare(bridge_resume())
    session.complete(bridge_stop())
    session.prepare(helper_call_resume())
    session.complete(helper_call_stop())
    session.prepare(helper_target_resume())
    session.complete(helper_target_stop())
    session.prepare(main_call_resume())
    session.complete(main_call_stop())

    session.prepare(caller_call_resume())
    session.complete(
        caller_call_stop(
            registers=HistoryRegisters(
                73,
                PROTECTED_CALL.virtual_address,
                0x7FC8,
                0x8FE0,
            ),
            ordinary_slot_address=0x7FC8,
        ),
    )
    protected_registers = HistoryRegisters(
        73,
        PROTECTED_CALL.virtual_address,
        0x7FC8,
        0x8FE0,
    )
    session.prepare(protected_call_resume(registers=protected_registers))
    session.complete(
        protected_call_stop(
            registers=HistoryRegisters(
                73,
                PROTECTED_TARGET.virtual_address,
                0x7FB0,
                0x8FD8,
            ),
            ordinary_slot_address=0x7FB0,
        ),
    )
    target_registers = HistoryRegisters(
        73,
        PROTECTED_TARGET.virtual_address,
        0x7FB0,
        0x8FD8,
    )
    session.prepare(
        ret_resume(
            registers=target_registers,
            ordinary_slot_address=target_registers.rsp,
        ),
    )
    session.complete(
        ret_stop(
            registers=HistoryRegisters(
                73,
                TERMINAL.virtual_address,
                0x7FB8,
                0x8FE0,
            ),
        ),
    )
    assert session._protected_stack_registers == (0x7FB8, 0x8FE0)
    assert session._registers.rsp == 0x7FB8
    assert session.finalize(cleanup()).events == 8


def test_history_block_rejects_stateful_string_edge_kind_without_comparing() -> None:
    class StatefulEdge(str):
        comparisons = 0

        def __eq__(self, other):
            type(self).comparisons += 1
            return super().__eq__(other)

        __hash__ = str.__hash__

    block = policy_for().blocks[0]
    with pytest.raises(ValueError, match="edge kind is unsupported"):
        replace(block, edge_kind=StatefulEdge(block.edge_kind))
    assert StatefulEdge.comparisons == 0


def test_history_session_rejects_coordinated_policy_snapshot_replacement() -> None:
    session = session_for()
    forged = session._policy_snapshot._replace(
        candidate_max_steps=session._policy_snapshot.candidate_max_steps + 1,
    )
    session._policy_snapshot = forged
    session._policy_snapshot_identity = forged

    with pytest.raises(GapFreeHistoryError, match="policy drifted"):
        session.prepare(call_resume())


def test_history_session_runtime_config_is_tuple_sealed() -> None:
    session = session_for()
    for legacy_field in ("_tid", "_load_biases", "_digests"):
        with pytest.raises(AttributeError):
            setattr(session, legacy_field, object())
    with pytest.raises(AttributeError):
        object.__setattr__(session._session_config, "tid", 74)

    forged = session._session_config._replace(tid=74)
    session._session_config = forged
    session._session_config_identity = forged
    with pytest.raises(GapFreeHistoryError, match="policy drifted"):
        session.prepare(
            call_resume(
                registers=HistoryRegisters(74, 0x400000, 0x8000, 0x9000),
            ),
        )


def test_history_session_rejects_in_place_register_mutation() -> None:
    session = session_for()
    drive_to_protected_target(session)
    with pytest.raises(AttributeError):
        object.__setattr__(session._registers, "rip", session._registers.rip + 2)

    original = session._registers
    session._registers = original._replace(rip=original.rip + 2)

    with pytest.raises(GapFreeHistoryError, match="policy drifted"):
        session.prepare(
            ret_resume(
                registers=HistoryRegisters(*session._registers),
                ordinary_slot_address=session._registers.rsp,
            ),
        )


def test_history_session_rejects_equality_spoof_register_skip() -> None:
    class EqualitySpoofInt(int):
        def __eq__(self, _other: object) -> bool:
            return True

        def __ne__(self, _other: object) -> bool:
            return False

        __hash__ = int.__hash__

    session = session_for()
    session.prepare(call_resume())
    session.complete(call_stop())
    registers = session._registers
    session._registers = HISTORY._HistoryRegistersSnapshot(
        registers.tid,
        EqualitySpoofInt(registers.rip),
        registers.rsp,
        registers.ssp,
    )

    with pytest.raises(GapFreeHistoryError, match="policy drifted"):
        session.prepare(helper_call_resume(ordinal=1))
    assert session._closed is True


def test_poisoned_history_session_cannot_be_reopened() -> None:
    session = session_for()
    with pytest.raises(GapFreeHistoryError, match="ordinal is not contiguous"):
        session.prepare(replace(call_resume(), ordinal=1))
    assert session._closed is True

    object.__setattr__(session, "_closed", False)
    with pytest.raises(GapFreeHistoryError, match="policy drifted"):
        session.prepare(call_resume())


def test_pending_history_resume_cannot_be_erased_and_replayed() -> None:
    session = session_for(
        policy_for(max_bytes=200, max_instructions=50),
    )
    session.prepare(call_resume())
    object.__setattr__(session, "_pending", None)

    with pytest.raises(GapFreeHistoryError, match="policy drifted"):
        session.prepare(call_resume())


def test_history_policy_digest_labels_are_session_owned() -> None:
    policy = policy_for()
    session = session_for(policy)
    forged = "f" * 64
    with pytest.raises(AttributeError):
        object.__setattr__(session, "_policy_sha256", forged)
    object.__setattr__(policy, "policy_sha256", forged)
    object.__setattr__(policy, "_minted_policy_sha256", forged)

    with pytest.raises(GapFreeHistoryError, match="policy drifted"):
        session.prepare(call_resume())


def test_owned_resume_snapshot_replays_singleblock_invariant() -> None:
    resume = call_resume()
    object.__setattr__(resume, "request", 0)
    session = session_for()

    with pytest.raises(GapFreeHistoryError, match="resume record is stale"):
        session.prepare(resume)


def test_owned_stop_snapshot_rejects_bool_neutral_metadata() -> None:
    stop = call_stop()
    object.__setattr__(stop, "ptrace_event", False)
    session = session_for()
    session.prepare(call_resume())

    with pytest.raises(GapFreeHistoryError, match="stop record is stale"):
        session.complete(stop)


def test_finalize_never_invokes_external_cleanup_validator_callback(
    monkeypatch,
) -> None:
    session = drive_valid()
    cleanup_row = cleanup()
    callback_called = False

    def forged_callback(_cleanup: HistoryCleanup) -> None:
        nonlocal callback_called
        callback_called = True
        session._steps = 1

    monkeypatch.setattr(HistoryCleanup, "__post_init__", forged_callback)
    assert session.finalize(cleanup_row).events == 8
    assert callback_called is False
