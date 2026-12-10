"""Security contract tests for the schema-v2 typed collector trace."""

from __future__ import annotations

import hashlib
import pickle

import pytest

from src.verification import forward_edge_collector_session as collector
from src.verification import forward_edge_typed_collector_trace as typed_trace
from src.verification.forward_edge_collector_session import (
    mint_collector_session_snapshot,
)
from src.verification.forward_edge_collector_trace import (
    CollectorStopState,
    begin_collector_trace,
)
from src.verification.forward_edge_typed_collector_trace import (
    TypedCollectorInstructionInput,
    TypedCollectorPostObservation,
    TypedCollectorStopState,
    TypedCollectorTraceError,
    begin_typed_collector_trace,
)
from tests.test_forward_edge_collector_session import (
    LIBC_BIAS,
    LIBC_START,
    ORDERED,
    runtime_index,
    snapshot as fixed_snapshot,
    typed_runtime_index,
)


SESSION_BINDING = hashlib.sha256(b"typed-collector-security-session").hexdigest()
FOREIGN_SESSION_BINDING = hashlib.sha256(
    b"typed-collector-security-foreign-session"
).hexdigest()


def _word_reader(values: dict[int, int]):
    def read_word(address: int) -> int:
        return values[address]

    return read_word


def _typed_snapshot(*, variant: str = "leave"):
    if variant == "ssp_read":
        index = runtime_index(
            libc_start_raw=bytes.fromhex("f3480f1ecb"),
            libc_start_mnemonic="rdsspq",
            libc_start_operands="rbx",
        )
    elif variant == "memory":
        index = runtime_index(
            libc_start_raw=bytes.fromhex("488b65f8"),
            libc_start_mnemonic="mov",
            libc_start_operands="rsp,qword ptr [rbp-0x8]",
        )
    else:
        index = typed_runtime_index(variant=variant)
    return mint_collector_session_snapshot(
        index,
        ORDERED,
    )


def _initial_stop(snapshot) -> TypedCollectorStopState:
    return TypedCollectorStopState(
        snapshot.snapshot_pid,
        ORDERED.root_entry_rip,
        0x9007,
        0xA000,
        True,
    )


def _legacy_initial_stop(snapshot) -> CollectorStopState:
    return CollectorStopState(
        snapshot.snapshot_pid,
        ORDERED.root_entry_rip,
        0x9007,
        0xA000,
    )


def _begin(*, variant: str = "leave", binding: str = SESSION_BINDING):
    sealed = _typed_snapshot(variant=variant)
    trace = begin_typed_collector_trace(
        sealed,
        _initial_stop(sealed),
        session_binding_sha256=binding,
    )
    return sealed, trace


def _post(stop: TypedCollectorStopState, register_name=None, register_value=None):
    return TypedCollectorPostObservation(stop, register_name, register_value)


def _complete_root(sealed, trace):
    request = trace.next_input_request()
    assert request.input_required is False
    assert request.instruction_index is None
    ticket = trace.prepare_resume(
        ORDERED.root_block_bytes,
        None,
        lambda _address: 1,
    )
    after = TypedCollectorStopState(
        sealed.snapshot_pid,
        LIBC_BIAS + LIBC_START.virtual_address,
        ticket.expected_rsp,
        ticket.expected_ssp,
        ticket.expected_ssp_available,
    )
    words = {
        after.rsp: ORDERED.root_return_rip,
        after.ssp: ORDERED.root_return_rip,
    }
    transition = trace.complete_stop(ticket, _post(after), _word_reader(words))
    return transition, words


def _instruction_input(request, *, pre_rsp, pre_ssp, source_value):
    return TypedCollectorInstructionInput(
        request.instruction_index,
        request.runtime_address,
        pre_rsp,
        pre_ssp,
        True,
        request.source_register,
        source_value,
        None,
        None,
    )


def _complete_leave_instruction(sealed, trace, *, source_value: int = 0xB000):
    request = trace.next_input_request()
    assert request is not None
    row = _instruction_input(
        request,
        pre_rsp=trace.current_stop.rsp,
        pre_ssp=trace.current_stop.ssp,
        source_value=source_value,
    )
    ticket = trace.prepare_resume(b"\xc9", row, lambda _address: 1)
    assert ticket.live_span_start_rip == request.runtime_address
    assert ticket.live_span_size == 1
    assert ticket.live_span_sha256 == hashlib.sha256(b"\xc9").hexdigest()
    after = TypedCollectorStopState(
        sealed.snapshot_pid,
        request.runtime_address + 1,
        source_value + 8,
        trace.current_stop.ssp,
        trace.current_stop.ssp_available,
    )
    transition = trace.complete_stop(ticket, _post(after), lambda _address: 1)
    return transition


def _complete_ret_instruction(sealed, trace):
    request = trace.next_input_request()
    assert request.input_required is False
    assert request.instruction_index is not None
    before = trace.current_stop
    words = {
        before.rsp: ORDERED.root_return_rip,
        before.ssp: ORDERED.root_return_rip,
    }
    ticket = trace.prepare_resume(b"\xc3", None, _word_reader(words))
    assert ticket.live_span_start_rip == request.runtime_address
    assert ticket.live_span_size == 1
    assert ticket.live_span_sha256 == hashlib.sha256(b"\xc3").hexdigest()
    after = TypedCollectorStopState(
        sealed.snapshot_pid,
        ORDERED.root_return_rip,
        ticket.expected_rsp,
        ticket.expected_ssp,
        ticket.expected_ssp_available,
    )
    transition = trace.complete_stop(ticket, _post(after), lambda _address: 1)
    return transition


def test_legacy_trace_contract_and_v1_digest_remain_unchanged() -> None:
    """Adding typed tracing must not widen or rewrite schema-v1 authority."""
    sealed = fixed_snapshot()

    assert sealed.schema_version == 1
    assert sealed.snapshot_sha256 == (
        "22d9ef22a21e21bfe48263ad5a514b84a02b6a0eb48f3ae5355cf31dd7aadc01"
    )
    assert hashlib.sha256(sealed.canonical_bytes()).hexdigest() == (
        "188091fb07586fb6b3cb75226b094a1c26f7ab53c2b87ed8e78d3fbabd88bf3e"
    )
    with pytest.raises(
        collector.CollectorSessionError,
        match="typed trace needs schema-v2 hot state",
    ):
        sealed.typed_trace_components()
    assert sealed.snapshot_sha256 == (
        "22d9ef22a21e21bfe48263ad5a514b84a02b6a0eb48f3ae5355cf31dd7aadc01"
    )
    legacy = begin_collector_trace(sealed, _legacy_initial_stop(sealed))
    assert legacy.schema_version == 1
    assert legacy.non_authoritative is True
    assert legacy.verifier_authority is False
    assert legacy.rollout_authority is False


def test_typed_trace_components_preserve_all_owned_table_identities() -> None:
    sealed = _typed_snapshot()

    instructions, effects, blocks, programs = sealed.typed_trace_components()

    assert instructions is sealed._instructions
    assert instructions is sealed._instructions_identity
    assert instructions is sealed.instructions
    assert effects is sealed._stack_effects
    assert effects is sealed._stack_effects_identity
    assert effects is sealed.stack_effects
    assert blocks is sealed._blocks
    assert blocks is sealed._blocks_identity
    assert blocks is sealed.blocks
    assert programs is sealed._stack_effect_programs
    assert programs is sealed._stack_effect_programs_identity
    for block, program in zip(blocks, programs, strict=True):
        if block.source_kind == "runtime_index":
            assert sealed.stack_effect_program_for(block) is program


def test_binary_primitive_encoder_sorts_dict_keys_deterministically() -> None:
    left = {"z": [None, True, 7], "a": {"b": "value"}}
    right = {"a": {"b": "value"}, "z": [None, True, 7]}

    assert typed_trace._canonical_bytes(left) == typed_trace._canonical_bytes(right)


def test_binary_primitive_encoder_domain_separates_every_supported_type() -> None:
    values = (None, False, True, 0, 1, "", [], {})
    encoded = [typed_trace._canonical_bytes(value) for value in values]

    assert len(set(encoded)) == len(values)
    assert typed_trace._canonical_bytes([1, 2]) != typed_trace._canonical_bytes({
        "0": 1,
        "1": 2,
    })


@pytest.mark.parametrize(
    "value",
    (-1, 1 << 64, "non-ascii-\N{SNOWMAN}", {1: "value"}, (), b"bytes", object()),
)
def test_binary_primitive_encoder_rejects_out_of_domain_values(value) -> None:
    with pytest.raises(TypedCollectorTraceError):
        typed_trace._canonical_bytes(value)


def test_binary_primitive_encoder_enforces_uint32_lengths() -> None:
    assert typed_trace._canonical_length(0) == b"\x00\x00\x00\x00"
    assert typed_trace._canonical_length((1 << 32) - 1) == b"\xff\xff\xff\xff"
    for value in (-1, 1 << 32, True, None):
        with pytest.raises(TypedCollectorTraceError, match="uint32"):
            typed_trace._canonical_length(value)


def test_typed_snapshot_fixture_has_exact_instruction_local_program() -> None:
    """Fixture itself must exercise a real dynamic source followed by RET."""
    sealed = _typed_snapshot()
    dynamic_rip = LIBC_BIAS + LIBC_START.virtual_address
    block = sealed.block_at(dynamic_rip)

    assert sealed.schema_version == collector.TYPED_SCHEMA_VERSION
    assert type(block) is collector.TypedCollectorBlock
    program = sealed.stack_effect_program_for(block)
    assert program is not None
    assert len(program) == 2
    assert program[0].runtime_address == dynamic_rip
    assert program[0].rsp_transform_kind == "register_add"
    assert program[0].rsp_source_register == "rbp"
    assert program[1].runtime_address == dynamic_rip + 1
    assert program[1].stack_delta == 8


def test_typed_begin_requires_exact_snapshot_stop_and_session_binding() -> None:
    typed = _typed_snapshot()
    with pytest.raises(TypedCollectorTraceError, match="schema-v2"):
        begin_typed_collector_trace(
            fixed_snapshot(),
            _initial_stop(typed),
            session_binding_sha256=SESSION_BINDING,
        )
    with pytest.raises(TypedCollectorTraceError, match="wrong exact type"):
        begin_typed_collector_trace(
            typed,
            _legacy_initial_stop(typed),
            session_binding_sha256=SESSION_BINDING,
        )
    with pytest.raises(TypedCollectorTraceError, match="session binding"):
        begin_typed_collector_trace(
            typed,
            _initial_stop(typed),
            session_binding_sha256="0" * 63,
        )


def test_typed_trace_binds_fresh_input_and_ret_slots_end_to_end() -> None:
    sealed, trace = _begin()
    root, _call_words = _complete_root(sealed, trace)
    effect = _complete_leave_instruction(sealed, trace)
    ret = _complete_ret_instruction(sealed, trace)
    result = trace.finish_terminal(b"\xf4")

    assert root.after.rip == LIBC_BIAS + LIBC_START.virtual_address
    assert root.live_span_start_rip == ORDERED.root_entry_rip
    assert root.live_span_size == len(ORDERED.root_block_bytes)
    assert root.live_span_sha256 == hashlib.sha256(
        ORDERED.root_block_bytes
    ).hexdigest()
    assert effect.before.rip == LIBC_BIAS + LIBC_START.virtual_address
    assert effect.after.rip == effect.before.rip + 1
    assert effect.live_span_start_rip == effect.before.rip
    assert effect.live_span_size == 1
    assert effect.live_span_sha256 == hashlib.sha256(b"\xc9").hexdigest()
    assert ret.after.rip == ORDERED.root_return_rip
    assert ret.live_span_start_rip == ret.before.rip
    assert ret.live_span_size == 1
    assert ret.live_span_sha256 == hashlib.sha256(b"\xc3").hexdigest()
    assert result.resume_count == 3
    assert result.completed_block_count == 2
    assert result.resume_stop_contract_bound is True
    assert result.live_collector_provenance_bound is False
    assert result.gap_free_history is False
    assert result.confinement_complete is False
    assert result.non_authoritative is True
    assert result.verifier_authority is False
    assert result.rollout_authority is False
    assert trace.transitions() == (root, effect, ret)


def test_instruction_input_rejects_wrong_identity_and_stale_register_value() -> None:
    sealed, trace = _begin()
    _complete_root(sealed, trace)
    request = trace.next_input_request()
    assert request is not None

    wrong_address = TypedCollectorInstructionInput(
        request.instruction_index,
        request.runtime_address + 1,
        trace.current_stop.rsp,
        trace.current_stop.ssp,
        trace.current_stop.ssp_available,
        request.source_register,
        0xB000,
        None,
        None,
    )
    with pytest.raises(TypedCollectorTraceError):
        trace.prepare_resume(b"\xc9", wrong_address, lambda _address: 1)

    sealed, trace = _begin()
    _complete_root(sealed, trace)
    request = trace.next_input_request()
    assert request is not None
    wrong_register = TypedCollectorInstructionInput(
        request.instruction_index,
        request.runtime_address,
        trace.current_stop.rsp,
        trace.current_stop.ssp,
        trace.current_stop.ssp_available,
        "r13",
        0xB000,
        None,
        None,
    )
    with pytest.raises(TypedCollectorTraceError):
        trace.prepare_resume(b"\xc9", wrong_register, lambda _address: 1)

    sealed, trace = _begin()
    _complete_root(sealed, trace)
    request = trace.next_input_request()
    assert request is not None
    stale_rsp = _instruction_input(
        request,
        pre_rsp=trace.current_stop.rsp + 8,
        pre_ssp=trace.current_stop.ssp,
        source_value=0xB000,
    )
    with pytest.raises(TypedCollectorTraceError):
        trace.prepare_resume(b"\xc9", stale_rsp, lambda _address: 1)


def test_non_memory_effect_rejects_spliced_memory_evidence() -> None:
    sealed, trace = _begin()
    _complete_root(sealed, trace)
    request = trace.next_input_request()
    assert request is not None
    row = TypedCollectorInstructionInput(
        request.instruction_index,
        request.runtime_address,
        trace.current_stop.rsp,
        trace.current_stop.ssp,
        trace.current_stop.ssp_available,
        request.source_register,
        0xB000,
        0xC000,
        0xD000,
    )

    with pytest.raises(TypedCollectorTraceError):
        trace.prepare_resume(b"\xc9", row, lambda _address: 1)


def _memory_input(trace, request, *, address: int, value: int):
    return TypedCollectorInstructionInput(
        request.instruction_index,
        request.runtime_address,
        trace.current_stop.rsp,
        trace.current_stop.ssp,
        trace.current_stop.ssp_available,
        request.source_register,
        0xB000,
        address,
        value,
    )


def test_memory_load_binds_computed_address_and_parent_read_word() -> None:
    sealed, trace = _begin(variant="memory")
    _complete_root(sealed, trace)
    request = trace.next_input_request()
    row = _memory_input(trace, request, address=0xAFF8, value=0xC000)

    ticket = trace.prepare_resume(
        bytes.fromhex("488b65f8"),
        row,
        _word_reader({0xAFF8: 0xC000}),
    )
    assert ticket.expected_rsp == 0xC000
    assert ticket.instruction_input_sha256 is not None

    sealed, trace = _begin(variant="memory")
    _complete_root(sealed, trace)
    request = trace.next_input_request()
    wrong_address = _memory_input(
        trace,
        request,
        address=0xB000,
        value=0xC000,
    )
    with pytest.raises(TypedCollectorTraceError):
        trace.prepare_resume(
            bytes.fromhex("488b65f8"),
            wrong_address,
            _word_reader({0xB000: 0xC000}),
        )

    sealed, trace = _begin(variant="memory")
    _complete_root(sealed, trace)
    request = trace.next_input_request()
    stale_word = _memory_input(trace, request, address=0xAFF8, value=0xC000)
    with pytest.raises(TypedCollectorTraceError, match="memory word"):
        trace.prepare_resume(
            bytes.fromhex("488b65f8"),
            stale_word,
            _word_reader({0xAFF8: 0xC008}),
        )


def test_changed_program_bytes_reject_before_ticket_mint() -> None:
    sealed, trace = _begin()
    _complete_root(sealed, trace)
    request = trace.next_input_request()
    assert request is not None
    row = _instruction_input(
        request,
        pre_rsp=trace.current_stop.rsp,
        pre_ssp=trace.current_stop.ssp,
        source_value=0xB000,
    )

    with pytest.raises(TypedCollectorTraceError):
        trace.prepare_resume(b"\x90", row, lambda _address: 1)
    with pytest.raises(TypedCollectorTraceError):
        trace.prepare_resume(b"\xc9\xc3", row, lambda _address: 1)


def test_ticket_program_and_input_digest_tamper_poison_session() -> None:
    sealed, trace = _begin()
    _complete_root(sealed, trace)
    request = trace.next_input_request()
    row = _instruction_input(
        request,
        pre_rsp=trace.current_stop.rsp,
        pre_ssp=trace.current_stop.ssp,
        source_value=0xB000,
    )
    ticket = trace.prepare_resume(b"\xc9", row, lambda _address: 1)
    after = TypedCollectorStopState(
        sealed.snapshot_pid,
        request.runtime_address + 1,
        0xB008,
        trace.current_stop.ssp,
        True,
    )
    object.__setattr__(ticket, "instruction_input_sha256", "0" * 64)
    with pytest.raises(TypedCollectorTraceError):
        trace.complete_stop(ticket, _post(after), lambda _address: 1)
    assert trace.poisoned is True

    sealed, trace = _begin()
    _complete_root(sealed, trace)
    request = trace.next_input_request()
    row = _instruction_input(
        request,
        pre_rsp=trace.current_stop.rsp,
        pre_ssp=trace.current_stop.ssp,
        source_value=0xB000,
    )
    ticket = trace.prepare_resume(b"\xc9", row, lambda _address: 1)
    after = TypedCollectorStopState(
        sealed.snapshot_pid,
        request.runtime_address + 1,
        0xB008,
        trace.current_stop.ssp,
        True,
    )
    object.__setattr__(ticket, "stack_effect_program_sha256", "0" * 64)
    with pytest.raises(TypedCollectorTraceError):
        trace.complete_stop(ticket, _post(after), lambda _address: 1)
    assert trace.poisoned is True


@pytest.mark.parametrize(
    "field",
    ("live_span_start_rip", "live_span_size", "live_span_sha256"),
)
def test_ticket_live_span_field_tamper_poison_session(field: str) -> None:
    sealed, trace = _begin()
    _complete_root(sealed, trace)
    request = trace.next_input_request()
    row = _instruction_input(
        request,
        pre_rsp=trace.current_stop.rsp,
        pre_ssp=trace.current_stop.ssp,
        source_value=0xB000,
    )
    ticket = trace.prepare_resume(b"\xc9", row, lambda _address: 1)
    assert ticket.live_span_start_rip == request.runtime_address
    assert ticket.live_span_size == 1
    assert ticket.live_span_sha256 == hashlib.sha256(b"\xc9").hexdigest()
    after = TypedCollectorStopState(
        sealed.snapshot_pid,
        request.runtime_address + 1,
        0xB008,
        trace.current_stop.ssp,
        True,
    )
    replacement = (
        "0" * 64
        if field == "live_span_sha256"
        else getattr(ticket, field) + 1
    )
    object.__setattr__(ticket, field, replacement)
    with pytest.raises(TypedCollectorTraceError):
        trace.complete_stop(ticket, _post(after), lambda _address: 1)
    assert trace.poisoned is True


def test_transcript_count_and_node_tamper_fail_before_next_resume() -> None:
    _sealed, trace = _begin()
    object.__setattr__(trace, "_state_seal", ())
    with pytest.raises(TypedCollectorTraceError, match="state seal"):
        trace.next_input_request()

    _sealed, trace = _begin()
    object.__setattr__(trace, "transcript_sha256", "0" * 64)
    with pytest.raises(TypedCollectorTraceError, match="state seal"):
        trace.next_input_request()

    sealed, trace = _begin()
    _complete_root(sealed, trace)
    object.__setattr__(trace, "resume_count", trace.resume_count + 1)
    with pytest.raises(TypedCollectorTraceError, match="state seal"):
        trace.next_input_request()

    sealed, trace = _begin()
    _complete_root(sealed, trace)
    assert trace._node is not None
    corrupted = trace._node.transition._replace(source_block_sha256="0" * 64)
    object.__setattr__(trace._node, "transition", corrupted)
    with pytest.raises(TypedCollectorTraceError):
        trace.transitions()


def test_finish_terminal_replays_and_rejects_oldest_historical_node_tamper() -> None:
    sealed, trace = _begin()
    _complete_root(sealed, trace)
    _complete_leave_instruction(sealed, trace)
    _complete_ret_instruction(sealed, trace)
    assert trace._node is not None
    assert trace._node.previous is not None
    oldest = trace._node.previous.previous
    assert oldest is not None
    assert oldest.previous is None
    corrupted = oldest.transition._replace(source_block_sha256="0" * 64)
    object.__setattr__(oldest, "transition", corrupted)

    with pytest.raises(TypedCollectorTraceError):
        trace.finish_terminal(b"\xf4")


@pytest.mark.parametrize(
    "newest_kind",
    ("root_block", "align_block", "leave_instruction"),
)
def test_transitions_reject_resealed_live_span_digest_mismatch(
    newest_kind: str,
) -> None:
    sealed, trace = _begin(
        variant="align" if newest_kind == "align_block" else "leave"
    )
    _complete_root(sealed, trace)
    if newest_kind == "align_block":
        before = trace.current_stop
        block = sealed.block_at(before.rip)
        assert type(block) is collector.TypedCollectorBlock
        pre_ret_rsp = before.rsp & -16
        ticket = trace.prepare_resume(
            bytes.fromhex("4883e4f0c3"),
            None,
            _word_reader({
                pre_ret_rsp: ORDERED.root_return_rip,
                before.ssp: ORDERED.root_return_rip,
            }),
        )
        assert ticket.live_span_sha256 == block.byte_checks_sha256
        after = TypedCollectorStopState(
            sealed.snapshot_pid,
            ORDERED.root_return_rip,
            ticket.expected_rsp,
            ticket.expected_ssp,
            ticket.expected_ssp_available,
        )
        transition = trace.complete_stop(
            ticket,
            _post(after),
            lambda _address: 1,
        )
        assert transition.live_span_sha256 == block.byte_checks_sha256
    elif newest_kind == "leave_instruction":
        _complete_leave_instruction(sealed, trace)
    node = trace._node
    assert node is not None
    assert node.transition.resume_mode == (
        "single_step" if newest_kind == "leave_instruction" else "single_block"
    )
    changed = node.transition._replace(live_span_sha256="0" * 64)
    previous_chain = (
        trace._initial_chain_identity
        if node.previous is None
        else node.previous.chain_sha256
    )
    changed_chain = typed_trace._transition_chain(previous_chain, changed)
    object.__setattr__(node, "transition", changed)
    object.__setattr__(node, "chain_sha256", changed_chain)
    object.__setattr__(node, "_seal", (
        node.previous,
        changed,
        (node.count, node.completed_block_count, changed_chain),
    ))
    object.__setattr__(trace, "transcript_sha256", changed_chain)
    trace._refresh_state_seal()

    assert typed_trace._node_has_valid_seal(node)
    assert trace._state_seal == trace._current_state_seal()
    with pytest.raises(TypedCollectorTraceError):
        trace.transitions()


def test_post_stop_failure_consumes_ticket_and_poisons_session() -> None:
    sealed, trace = _begin()
    ticket = trace.prepare_resume(
        ORDERED.root_block_bytes,
        None,
        lambda _address: 1,
    )
    with pytest.raises(TypedCollectorTraceError, match="already pending"):
        trace.prepare_resume(ORDERED.root_block_bytes, None, lambda _address: 1)
    assert trace.poisoned is False
    good = TypedCollectorStopState(
        sealed.snapshot_pid,
        LIBC_BIAS + LIBC_START.virtual_address,
        ticket.expected_rsp,
        ticket.expected_ssp,
        ticket.expected_ssp_available,
    )
    wrong = TypedCollectorStopState(
        good.tid,
        good.rip + 1,
        good.rsp,
        good.ssp,
        good.ssp_available,
    )
    words = _word_reader({
        good.rsp: ORDERED.root_return_rip,
        good.ssp: ORDERED.root_return_rip,
    })

    with pytest.raises(TypedCollectorTraceError):
        trace.complete_stop(ticket, _post(wrong), words)
    with pytest.raises(TypedCollectorTraceError):
        trace.complete_stop(ticket, _post(good), words)
    with pytest.raises(TypedCollectorTraceError):
        trace.prepare_resume(ORDERED.root_block_bytes, None, lambda _address: 1)


def test_ticket_replay_and_cross_session_splice_fail_closed() -> None:
    sealed, first = _begin(binding=SESSION_BINDING)
    _foreign_sealed, second = _begin(binding=FOREIGN_SESSION_BINDING)
    ticket = first.prepare_resume(
        ORDERED.root_block_bytes,
        None,
        lambda _address: 1,
    )
    second.prepare_resume(
        ORDERED.root_block_bytes,
        None,
        lambda _address: 1,
    )
    after = TypedCollectorStopState(
        sealed.snapshot_pid,
        LIBC_BIAS + LIBC_START.virtual_address,
        ticket.expected_rsp,
        ticket.expected_ssp,
        ticket.expected_ssp_available,
    )
    words = _word_reader({
        after.rsp: ORDERED.root_return_rip,
        after.ssp: ORDERED.root_return_rip,
    })

    with pytest.raises(TypedCollectorTraceError):
        second.complete_stop(ticket, _post(after), words)
    assert second.poisoned is True

    first.complete_stop(ticket, _post(after), words)
    with pytest.raises(TypedCollectorTraceError):
        first.complete_stop(ticket, _post(after), words)


def test_ret_uses_effective_instruction_local_rsp_and_ssp_slots() -> None:
    sealed, trace = _begin()
    _complete_root(sealed, trace)
    _complete_leave_instruction(sealed, trace, source_value=0xB000)
    before = trace.current_stop
    assert before.rsp == 0xB008

    with pytest.raises(TypedCollectorTraceError):
        trace.prepare_resume(
            b"\xc3",
            None,
            _word_reader({
                before.rsp: ORDERED.root_return_rip,
                before.ssp: ORDERED.root_return_rip + 1,
            }),
        )
    with pytest.raises(TypedCollectorTraceError, match="sealed block"):
        trace.prepare_resume(
            b"\xc3",
            None,
            _word_reader({before.rsp: 0xDEAD, before.ssp: 0xDEAD}),
        )


def test_current_rsp_alignment_program_runs_as_one_exact_block() -> None:
    sealed, trace = _begin(variant="align")
    _complete_root(sealed, trace)
    request = trace.next_input_request()
    before = trace.current_stop
    pre_ret_rsp = before.rsp & -16
    words = {
        pre_ret_rsp: ORDERED.root_return_rip,
        before.ssp: ORDERED.root_return_rip,
    }

    assert request.resume_mode == "single_block"
    assert request.input_required is False
    ticket = trace.prepare_resume(
        bytes.fromhex("4883e4f0c3"),
        None,
        _word_reader(words),
    )
    assert ticket.expected_rsp == pre_ret_rsp + 8
    assert ticket.expected_ssp == before.ssp + 8
    assert ticket.block_completed is True
    after = TypedCollectorStopState(
        sealed.snapshot_pid,
        ORDERED.root_return_rip,
        ticket.expected_rsp,
        ticket.expected_ssp,
        True,
    )
    transition = trace.complete_stop(ticket, _post(after), lambda _address: 1)
    assert transition.block_completed is True


def test_runtime_single_block_hashes_instruction_subranges_as_memoryviews(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sealed, trace = _begin(variant="align")
    _complete_root(sealed, trace)
    before = trace.current_stop
    block = sealed.block_at(before.rip)
    assert type(block) is collector.TypedCollectorBlock
    pre_ret_rsp = before.rsp & -16
    words = {
        pre_ret_rsp: ORDERED.root_return_rip,
        before.ssp: ORDERED.root_return_rip,
    }
    full_span = bytes.fromhex("4883e4f0c3")
    hash_calls: list[tuple[bool, bytes]] = []
    original_sha256 = typed_trace.hashlib.sha256

    def recording_sha256(data=b"", *args, **kwargs):
        hash_calls.append((isinstance(data, memoryview), bytes(data)))
        return original_sha256(data, *args, **kwargs)

    monkeypatch.setattr(typed_trace.hashlib, "sha256", recording_sha256)
    ticket = trace.prepare_resume(full_span, None, _word_reader(words))

    assert (True, bytes.fromhex("4883e4f0")) in hash_calls
    assert (True, b"\xc3") in hash_calls
    assert not any(payload == full_span for _is_memoryview, payload in hash_calls)
    assert ticket.live_span_sha256 == block.byte_checks_sha256


@pytest.mark.parametrize(
    ("variant", "live_bytes", "source_value", "rsp_delta", "ssp_delta", "post_value"),
    (
        ("register", bytes.fromhex("4c89ec"), 0xB000, None, 0, None),
        ("ssp", bytes.fromhex("f3480faeeb"), 2, 0, 16, 2),
        ("ssp_read", bytes.fromhex("f3480f1ecb"), 0x1234, 0, 0, "ssp"),
    ),
)
def test_external_transform_variants_bind_exact_pre_and_post_state(
    variant: str,
    live_bytes: bytes,
    source_value: int,
    rsp_delta: int | None,
    ssp_delta: int,
    post_value: int | str | None,
) -> None:
    sealed, trace = _begin(variant=variant)
    _complete_root(sealed, trace)
    request = trace.next_input_request()
    before = trace.current_stop
    assert request.resume_mode == "single_step"
    assert request.input_required is True
    row = TypedCollectorInstructionInput(
        request.instruction_index,
        request.runtime_address,
        before.rsp,
        before.ssp,
        before.ssp_available,
        request.source_register,
        source_value,
        None,
        None,
    )
    ticket = trace.prepare_resume(live_bytes, row, lambda _address: 1)
    expected_rsp = source_value if rsp_delta is None else before.rsp + rsp_delta
    expected_ssp = before.ssp + ssp_delta
    assert ticket.expected_rsp == expected_rsp
    assert ticket.expected_ssp == expected_ssp
    expected_post_value = before.ssp if post_value == "ssp" else post_value
    assert ticket.expected_post_register_value == expected_post_value
    after = TypedCollectorStopState(
        sealed.snapshot_pid,
        ticket.expected_next_rips[0],
        expected_rsp,
        expected_ssp,
        True,
    )
    observation = _post(
        after,
        request.source_register if expected_post_value is not None else None,
        expected_post_value,
    )
    transition = trace.complete_stop(ticket, observation, lambda _address: 1)
    assert transition.block_completed is False
    assert transition.instruction_input_sha256 == ticket.instruction_input_sha256


def test_ssp_post_register_mismatch_consumes_ticket_and_poisons() -> None:
    sealed, trace = _begin(variant="ssp")
    _complete_root(sealed, trace)
    request = trace.next_input_request()
    before = trace.current_stop
    row = TypedCollectorInstructionInput(
        request.instruction_index,
        request.runtime_address,
        before.rsp,
        before.ssp,
        before.ssp_available,
        request.source_register,
        2,
        None,
        None,
    )
    ticket = trace.prepare_resume(
        bytes.fromhex("f3480faeeb"),
        row,
        lambda _address: 1,
    )
    after = TypedCollectorStopState(
        sealed.snapshot_pid,
        ticket.expected_next_rips[0],
        ticket.expected_rsp,
        ticket.expected_ssp,
        True,
    )
    with pytest.raises(TypedCollectorTraceError, match="register"):
        trace.complete_stop(ticket, _post(after, "rbx", 3), lambda _address: 1)
    assert trace.poisoned is True


def test_unavailable_ssp_and_polymorphic_rows_reject() -> None:
    sealed = _typed_snapshot(variant="ssp")
    unavailable = TypedCollectorStopState(
        sealed.snapshot_pid,
        ORDERED.root_entry_rip,
        0x9007,
        0,
        False,
    )
    trace = begin_typed_collector_trace(
        sealed,
        unavailable,
        session_binding_sha256=SESSION_BINDING,
    )
    with pytest.raises(TypedCollectorTraceError):
        trace.prepare_resume(ORDERED.root_block_bytes, None, lambda _address: 1)

    sealed, trace = _begin()
    _complete_root(sealed, trace)
    with pytest.raises((TypeError, TypedCollectorTraceError)):
        trace.prepare_resume(b"\xc9", object(), lambda _address: 1)


def test_typed_authority_objects_are_nonserializable_and_tamper_evident() -> None:
    sealed, trace = _begin()
    ticket = trace.prepare_resume(
        ORDERED.root_block_bytes,
        None,
        lambda _address: 1,
    )

    with pytest.raises(TypeError):
        pickle.dumps(ticket)
    with pytest.raises(TypeError):
        pickle.dumps(trace)

    object.__setattr__(trace, "verifier_authority", True)
    with pytest.raises(TypedCollectorTraceError):
        trace.next_input_request()
