"""Hostile tests for stopped write-block request/response sequencing."""

from __future__ import annotations

from dataclasses import replace
import hashlib

import pytest

from src.verification import forward_edge_tool_runner as tool_runner
from src.verification import (
    forward_edge_asan_interceptor_write_protocol as write_protocol,
)
from src.verification.forward_edge_asan_interceptor_write_block import (
    bind_asan_interceptor_write_block,
)
from src.verification.forward_edge_asan_interceptor_write_protocol import (
    GENESIS_SHA256,
    MAX_FRAME_BYTES,
    SINGLEBLOCK,
    SINGLESTEP,
    PRE_INSTRUCTION_REGISTER_NAMES,
    WritePreInstructionRegisters,
    WriteTraceProtocolError,
    WriteTraceProtocolSession,
    answer_write_block_request,
    authorize_write_trace_resume,
    bind_write_block_disjoint_certificate,
    encode_write_trace_frame,
    make_next_write_block_request,
    make_write_block_request,
    parse_write_trace_frame,
)
from src.verification.forward_edge_disassembly import (
    ExactDecodedInstruction,
    ExactDecodedSpan,
    ExactSpan,
    ExactSpanManifest,
    ExecutableSegment,
    ToolVersions,
)
from src.verification.forward_edge_tool_runner import (
    ImmutableObjectDecodeRequest,
    ImmutableObjectDecodeResult,
)


NONCE = "a" * 32
TOOLS = ToolVersions(
    "GNU readelf 2.42",
    "GNU objdump 2.42",
    "GNU nm 2.42",
)


def _block(
    *,
    writes: bool,
    stack_writes_only: bool = False,
    memset_loop: bool = False,
):
    elf_sha256 = ("3" if writes else "2") * 64
    first_raw = b"\x48\x89\x03" if writes else b"\x48\x89\xd8"
    first_operands = "QWORD PTR [rbx],rax" if writes else "rax,rbx"
    rows = (
        ExactDecodedInstruction(
            0x1100, b"\x40\x88\x38", "mov", "BYTE PTR [rax],dil",
            0, "none", 0x1103, None, "none",
            hashlib.sha256(b"\x40\x88\x38").hexdigest(),
        ),
        ExactDecodedInstruction(
            0x1103, b"\x48\x83\xc0\x02", "add", "rax,0x2",
            0, "none", 0x1107, None, "none",
            hashlib.sha256(b"\x48\x83\xc0\x02").hexdigest(),
        ),
        ExactDecodedInstruction(
            0x1107, b"\x40\x88\x78\xff", "mov",
            "BYTE PTR [rax-0x1],dil", 0, "none", 0x110B,
            None, "none", hashlib.sha256(b"\x40\x88\x78\xff").hexdigest(),
        ),
        ExactDecodedInstruction(
            0x110B, b"\x4c\x39\xc0", "cmp", "rax,r8",
            0, "none", 0x110E, None, "none",
            hashlib.sha256(b"\x4c\x39\xc0").hexdigest(),
        ),
        ExactDecodedInstruction(
            0x110E, b"\x75\xf0", "jne", "0x1100",
            0, "conditional", 0x1110, 0x1100, "candidate",
            hashlib.sha256(b"\x75\xf0").hexdigest(),
        ),
    ) if memset_loop else (
        ExactDecodedInstruction(
            0x1100,
            first_raw,
            "mov",
            first_operands,
            0,
            "none",
            0x1103,
            None,
            "none",
            hashlib.sha256(first_raw).hexdigest(),
        ),
        ExactDecodedInstruction(
            0x1103,
            b"\xc3",
            "ret",
            "",
            8,
            "ret",
            None,
            None,
            "none",
            hashlib.sha256(b"\xc3").hexdigest(),
        ),
    ) if not stack_writes_only else (
        ExactDecodedInstruction(
            0x1100,
            b"\x53",
            "push",
            "rbx",
            0,
            "none",
            0x1101,
            None,
            "none",
            hashlib.sha256(b"\x53").hexdigest(),
        ),
        ExactDecodedInstruction(
            0x1101,
            b"\xe8\x00\x00\x00\x00",
            "call",
            "0x1106",
            -8,
            "call_direct",
            0x1106,
            0x1106,
            "external",
            hashlib.sha256(b"\xe8\x00\x00\x00\x00").hexdigest(),
        ),
    )
    span = ExactSpan(rows[0].address, rows[-1].end_rip)
    decoded = ExactDecodedSpan(
        span,
        rows,
        hashlib.sha256(b"".join(row.raw_bytes for row in rows)).hexdigest(),
    )
    request = ImmutableObjectDecodeRequest(
        3,
        "/usr/lib/libasan.so.8",
        elf_sha256,
        "ET_DYN",
        (span,),
    )
    manifest = ExactSpanManifest(
        "sha256:" + "1" * 64,
        TOOLS,
        elf_sha256,
        "ET_DYN",
        (ExecutableSegment(0x1000, 0x1000, 0, 0x1000, "RE", 0x1000),),
        (decoded,),
    )
    result = ImmutableObjectDecodeResult(
        tool_runner._DECODE_RESULT_TOKEN,
        request,
        manifest,
    )
    return bind_asan_interceptor_write_block(
        result,
        load_bias=0x7F0000000000,
    )


def _request(block, *, sequence: int = 1, previous: str = GENESIS_SHA256):
    return make_write_block_request(
        session_nonce=NONCE,
        sequence=sequence,
        tracee_pid=4242,
        stopped_rip=block.runtime_start,
        object_index=block.object_index,
        load_bias=block.load_bias,
        virtual_start=block.virtual_start,
        virtual_end=block.virtual_end,
        decoder_request_sha256=block.decoder_request_sha256,
        previous_transition_sha256=previous,
    )


@pytest.mark.parametrize(
    ("writes", "mode"),
    ((False, SINGLEBLOCK), (True, SINGLESTEP)),
)
def test_exact_response_mints_mode_bound_resume_permit(
    writes: bool,
    mode: str,
) -> None:
    block = _block(writes=writes)
    request = _request(block)
    response = answer_write_block_request(request, block)
    permit = authorize_write_trace_resume(request, response)

    assert response.resume_mode == mode
    assert permit.resume_mode == mode
    assert permit.request_sha256 == request.request_sha256
    assert permit.response_sha256 == response.response_sha256
    assert permit.tracee_stopped_until_permit is True
    assert permit.next_stop_required_before_next_request is True


def test_stack_only_write_block_uses_singleblock() -> None:
    block = _block(writes=True, stack_writes_only=True)
    assert block.requires_single_step is True

    conservative = answer_write_block_request(_request(block), block)
    response = answer_write_block_request(
        _request(block),
        block,
        stack_only_nonstack_watchpoint_bound=True,
    )

    assert conservative.resume_mode == SINGLESTEP
    assert response.resume_mode == SINGLEBLOCK


def test_stack_only_acceleration_requires_exact_bool_capability() -> None:
    block = _block(writes=True, stack_writes_only=True)

    with pytest.raises(WriteTraceProtocolError, match="differs"):
        answer_write_block_request(
            _request(block),
            block,
            stack_only_nonstack_watchpoint_bound=1,  # type: ignore[arg-type]
        )


def test_next_request_chains_exact_prior_transition() -> None:
    block = _block(writes=False)
    first = _request(block)
    permit = authorize_write_trace_resume(
        first,
        answer_write_block_request(first, block),
    )
    second = make_next_write_block_request(
        permit,
        stopped_rip=block.runtime_start,
        object_index=block.object_index,
        load_bias=block.load_bias,
        virtual_start=block.virtual_start,
        virtual_end=block.virtual_end,
        decoder_request_sha256=block.decoder_request_sha256,
    )

    assert second.sequence == 2
    assert second.previous_transition_sha256 == permit.transition_sha256
    assert second.session_nonce == first.session_nonce
    assert second.tracee_pid == first.tracee_pid


def test_request_and_response_wire_frames_round_trip_exactly() -> None:
    block = _block(writes=True)
    request = _request(block)
    response = answer_write_block_request(request, block)

    assert parse_write_trace_frame(
        encode_write_trace_frame(request)
    ) == request
    assert parse_write_trace_frame(
        encode_write_trace_frame(response)
    ) == response


@pytest.mark.parametrize(
    "raw",
    (
        b"[]\n",
        b'{"kind":"unknown"}\n',
        b'{"kind":"write_block_request","kind":"write_block_request"}\n',
        b'{"kind":"write_block_request","extra":1}\n',
        b'{"kind":"write_block_request"}',
        b'{"kind":"write_block_request"}\r\n',
        b"\xff\n",
        b"x" * MAX_FRAME_BYTES + b"\n",
    ),
)
def test_wire_parser_rejects_malformed_extended_or_oversized_frames(
    raw: bytes,
) -> None:
    with pytest.raises(WriteTraceProtocolError):
        parse_write_trace_frame(raw)


def test_cross_spliced_request_block_or_response_fails_closed() -> None:
    clean = _block(writes=False)
    writing = _block(writes=True)
    request = _request(clean)
    with pytest.raises(WriteTraceProtocolError, match="differs"):
        answer_write_block_request(request, writing)

    response = answer_write_block_request(request, clean)
    other = _request(writing)
    with pytest.raises(WriteTraceProtocolError, match="does not bind"):
        authorize_write_trace_resume(other, response)


def test_stale_request_response_and_permit_digests_are_rejected() -> None:
    block = _block(writes=False)
    request = _request(block)
    response = answer_write_block_request(request, block)
    permit = authorize_write_trace_resume(request, response)

    with pytest.raises(ValueError, match="request is malformed"):
        replace(request, request_sha256="0" * 64)
    with pytest.raises(ValueError, match="response is malformed"):
        replace(response, resume_mode=SINGLESTEP)
    with pytest.raises(ValueError, match="permit is malformed"):
        replace(permit, next_stop_required_before_next_request=False)


@pytest.mark.parametrize(
    "changes",
    (
        {"sequence": 0},
        {"sequence": 2},
        {"previous_transition_sha256": "0" * 64},
        {"tracee_pid": 0},
        {"session_nonce": "A" * 32},
        {"stopped_rip": 0x7F0000001101},
        {"previous_transition_sha256": "x" * 64},
    ),
)
def test_malformed_or_nonmatching_stop_identity_is_rejected(
    changes: dict[str, object],
) -> None:
    block = _block(writes=False)
    kwargs = {
        "session_nonce": NONCE,
        "sequence": 1,
        "tracee_pid": 4242,
        "stopped_rip": block.runtime_start,
        "object_index": block.object_index,
        "load_bias": block.load_bias,
        "virtual_start": block.virtual_start,
        "virtual_end": block.virtual_end,
        "decoder_request_sha256": block.decoder_request_sha256,
        "previous_transition_sha256": GENESIS_SHA256,
    }
    kwargs.update(changes)
    with pytest.raises(ValueError, match="request is malformed"):
        make_write_block_request(**kwargs)  # type: ignore[arg-type]


def _session_begin(
    session: WriteTraceProtocolSession,
    block,
):
    values = [0] * len(PRE_INSTRUCTION_REGISTER_NAMES)
    values[PRE_INSTRUCTION_REGISTER_NAMES.index("rip")] = block.runtime_start
    return session.begin_stopped_block(
        stopped_rip=block.runtime_start,
        object_index=block.object_index,
        load_bias=block.load_bias,
        virtual_start=block.virtual_start,
        virtual_end=block.virtual_end,
        decoder_request_sha256=block.decoder_request_sha256,
        pre_instruction_registers=WritePreInstructionRegisters(tuple(values)),
    )


class _MonitorPlan:
    plan_sha256 = "b" * 64
    _state = b"exact-monitor-plan"
    registrations = tuple(
        type("Registration", (), {
            "runtime_slot_address": 0xA80000 + ordinal * 8,
        })()
        for ordinal in range(11)
    )

    def canonical_bytes(self) -> bytes:
        return self._state


def test_disjoint_block_certificate_mints_singleblock_and_transcript() -> None:
    block = _block(writes=True)
    plan = _MonitorPlan()
    session = WriteTraceProtocolSession(
        session_nonce=NONCE,
        tracee_pid=4242,
        monitor_plan=plan,
        whole_interval_bound=True,
    )
    request = _session_begin(session, block)
    certificate = session.bind_pending_disjoint_certificate(block)
    response = answer_write_block_request(
        request,
        block,
        disjoint_certificate=certificate,
    )
    permit = session.accept_response(response, block, certificate)

    assert session._pending_registers is not None
    assert certificate == bind_write_block_disjoint_certificate(
        block,
        session._pending_registers,
        plan,
    )
    assert response.resume_mode == SINGLEBLOCK
    assert response.disjoint_certificate_sha256 == (
        certificate.certificate_sha256
    )
    assert session.consume_resume_permit(permit) == SINGLEBLOCK
    transcript = session.finish_observed_stop(
        stopped_rip=block.runtime_start,
    )
    row = transcript.canonical_payload()["transitions"][0]
    assert row["write_footprint"] is None
    assert row["write_block_disjoint_certificate"][
        "certificate_sha256"
    ] == certificate.certificate_sha256


def test_disjoint_block_certificate_rejects_slot_overlap() -> None:
    block = _block(writes=True)
    plan = _MonitorPlan()
    values = [0] * len(PRE_INSTRUCTION_REGISTER_NAMES)
    values[PRE_INSTRUCTION_REGISTER_NAMES.index("rbx")] = 0xA80000
    values[PRE_INSTRUCTION_REGISTER_NAMES.index("rip")] = block.runtime_start
    registers = WritePreInstructionRegisters(tuple(values))

    with pytest.raises(WriteTraceProtocolError, match="not disjoint"):
        bind_write_block_disjoint_certificate(block, registers, plan)


def test_disjoint_certificate_binds_both_memset_loop_writes() -> None:
    block = _block(writes=True, memset_loop=True)
    plan = _MonitorPlan()
    values = [0] * len(PRE_INSTRUCTION_REGISTER_NAMES)
    values[PRE_INSTRUCTION_REGISTER_NAMES.index("rax")] = 0xB00000
    values[PRE_INSTRUCTION_REGISTER_NAMES.index("r8")] = 0xB01000
    values[PRE_INSTRUCTION_REGISTER_NAMES.index("rip")] = block.runtime_start
    registers = WritePreInstructionRegisters(tuple(values))

    certificate = bind_write_block_disjoint_certificate(
        block, registers, plan,
    )

    assert tuple(
        (row.write_start, row.write_end) for row in certificate.footprints
    ) == ((0xB00000, 0xB00001), (0xB00001, 0xB00002))


def test_disjoint_certificate_is_builder_only_and_rejects_tampering() -> None:
    block = _block(writes=True)
    plan = _MonitorPlan()
    values = [0] * len(PRE_INSTRUCTION_REGISTER_NAMES)
    values[PRE_INSTRUCTION_REGISTER_NAMES.index("rip")] = block.runtime_start
    registers = WritePreInstructionRegisters(tuple(values))

    with pytest.raises(TypeError, match="builder-minted"):
        write_protocol.WriteBlockDisjointCertificate(
            object(), block, registers, plan, plan.plan_sha256,
            tuple(
                (row.runtime_slot_address, row.runtime_slot_address + 8)
                for row in plan.registrations
            ),
            (),
            "0" * 64,
        )

    certificate = bind_write_block_disjoint_certificate(
        block, registers, plan,
    )
    object.__setattr__(certificate, "protected_spans", ((1, 9),) * 11)
    with pytest.raises(ValueError, match="malformed"):
        certificate.__post_init__()


def test_single_owner_session_chains_two_complete_stop_resume_cycles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    block = _block(writes=False)
    session = WriteTraceProtocolSession(
        session_nonce=NONCE,
        tracee_pid=4242,
    )

    first = _session_begin(session, block)
    first_permit = session.accept_response(
        answer_write_block_request(first, block), block
    )
    assert session.consume_resume_permit(first_permit) == SINGLEBLOCK

    second = _session_begin(session, block)
    assert second.sequence == 2
    assert (
        second.previous_transition_sha256
        == first_permit.transition_sha256
    )
    second_permit = session.accept_response(
        answer_write_block_request(second, block), block
    )
    assert session.consume_resume_permit(second_permit) == SINGLEBLOCK
    transcript = session.finish_observed_stop(
        stopped_rip=block.runtime_start
    )

    assert session.state == "complete"
    assert session.resume_count == 2
    assert transcript.resume_count == 2
    assert transcript.terminal_stopped_rip == block.runtime_start
    assert transcript.final_transition_sha256 == (
        second_permit.transition_sha256
    )
    assert transcript.transitions == (
        (
            first,
            answer_write_block_request(first, block),
            first_permit,
            session._transitions[0][3],
            block,
            None,
        ),
        (
            second,
            answer_write_block_request(second, block),
            second_permit,
            session._transitions[1][3],
            block,
            None,
        ),
    )
    canonical_calls = 0
    original_canonical_bytes = type(block).canonical_bytes

    def counted_canonical_bytes(value):
        nonlocal canonical_calls
        canonical_calls += 1
        return original_canonical_bytes(value)

    monkeypatch.setattr(type(block), "canonical_bytes", counted_canonical_bytes)
    payload = transcript.canonical_payload()
    assert canonical_calls <= 4
    assert payload["transcript_sha256"] == transcript.transcript_sha256
    assert len(payload["classified_blocks"]) == 1
    assert payload["pre_instruction_register_names"] == list(
        PRE_INSTRUCTION_REGISTER_NAMES
    )
    assert all(
        row["write_block_sha256"] == block.block_sha256
        and "write_block" not in row
        and len(row["pre_instruction_register_values"]) == 27
        for row in payload["transitions"]
    )
    assert payload["flags"] == {
        "classified_blocks_bound": True,
        "complete_write_history_bound": False,
        "decoded_write_footprints_bound": True,
        "gap_free_resume_ledger_bound": True,
        "non_authoritative": True,
        "pre_instruction_registers_bound": True,
        "rollout_authority": False,
        "runtime_protocol_observed": True,
        "terminal_stop_observed": True,
        "test_evolution_authority": False,
        "verifier_authority": False,
        "whole_interval_bound": False,
    }
    assert payload["source_monitor_plan_sha256"] is None
    object.__setattr__(transcript, "resume_count", 3)
    with pytest.raises(ValueError, match="malformed"):
        transcript.canonical_bytes()


def test_session_binds_current_write_footprint_before_resume() -> None:
    block = _block(writes=True)
    session = WriteTraceProtocolSession(session_nonce=NONCE, tracee_pid=4242)
    request = _session_begin(session, block)
    permit = session.accept_response(
        answer_write_block_request(request, block), block
    )
    assert session._pending_footprint is not None
    assert session._pending_footprint.write_start == 0
    assert session._pending_footprint.write_size == 8
    session.consume_resume_permit(permit)
    transcript = session.finish_observed_stop(stopped_rip=block.runtime_start)
    row = transcript.canonical_payload()["transitions"][0]
    assert row["write_footprint"]["write_start"] == 0


def test_transcript_canonicalization_builds_payload_once(monkeypatch) -> None:
    block = _block(writes=False)
    session = WriteTraceProtocolSession(session_nonce=NONCE, tracee_pid=4242)
    request = _session_begin(session, block)
    permit = session.accept_response(
        answer_write_block_request(request, block), block
    )
    session.consume_resume_permit(permit)
    transcript = session.finish_observed_stop(stopped_rip=block.runtime_start)
    calls = 0
    original = type(transcript)._payload

    def counted(self, *, include_digest: bool):
        nonlocal calls
        calls += 1
        return original(self, include_digest=include_digest)

    monkeypatch.setattr(type(transcript), "_payload", counted)
    encoded = transcript.canonical_bytes()

    assert calls == 1
    assert encoded == transcript.canonical_bytes()
    assert calls == 2


def test_session_answer_pending_block_shares_validation_before_resume(
    monkeypatch,
) -> None:
    block = _block(writes=False)
    session = WriteTraceProtocolSession(session_nonce=NONCE, tracee_pid=4242)
    _session_begin(session, block)
    calls = 0
    original = type(block).canonical_bytes

    def counted(value):
        nonlocal calls
        calls += 1
        return original(value)

    monkeypatch.setattr(type(block), "canonical_bytes", counted)
    response, permit = session.answer_pending_block(block)

    assert response.block_sha256 == block.block_sha256
    # Response binding validates once. Session-owned footprint construction
    # shares that validation; standalone binders retain full validation.
    assert calls == 1
    assert session.consume_resume_permit(permit) == SINGLEBLOCK
    assert calls == 2


def test_session_rejects_tampered_write_footprint_before_resume() -> None:
    block = _block(writes=True)
    session = WriteTraceProtocolSession(session_nonce=NONCE, tracee_pid=4242)
    request = _session_begin(session, block)
    permit = session.accept_response(
        answer_write_block_request(request, block), block
    )
    assert session._pending_footprint is not None
    object.__setattr__(session._pending_footprint, "write_start", 1)

    with pytest.raises(WriteTraceProtocolError, match="stale"):
        session.consume_resume_permit(permit)
    assert session.state == "poisoned"


def test_session_rejects_unbindable_write_before_resume(monkeypatch) -> None:
    block = _block(writes=True)
    session = WriteTraceProtocolSession(session_nonce=NONCE, tracee_pid=4242)
    request = _session_begin(session, block)

    def reject_unsupported(_block, _registers):
        raise write_protocol.X86WriteFootprintError("unsupported write")

    monkeypatch.setattr(
        write_protocol, "bind_current_block_write_footprint",
        reject_unsupported,
    )
    with pytest.raises(
        WriteTraceProtocolError,
        match=(
            "does not bind the stop: X86WriteFootprintError: "
            "unsupported write; sequence=1 stopped_rip=0x7f0000001100 "
            "virtual_rip=0x1100 object_index=3 mnemonic=mov "
            "operands='QWORD PTR \\[rbx\\],rax' instruction_hex=488903"
        ),
    ):
        session.accept_response(
            answer_write_block_request(request, block), block
        )
    assert session.state == "poisoned"
    assert session.resume_count == 0


def test_session_rejects_pre_instruction_registers_from_another_stop() -> None:
    block = _block(writes=False)
    values = [0] * len(PRE_INSTRUCTION_REGISTER_NAMES)
    values[PRE_INSTRUCTION_REGISTER_NAMES.index("rip")] = (
        block.runtime_start + 1
    )
    session = WriteTraceProtocolSession(session_nonce=NONCE, tracee_pid=4242)

    with pytest.raises(WriteTraceProtocolError, match="registers differ"):
        session.begin_stopped_block(
            stopped_rip=block.runtime_start,
            object_index=block.object_index,
            load_bias=block.load_bias,
            virtual_start=block.virtual_start,
            virtual_end=block.virtual_end,
            decoder_request_sha256=block.decoder_request_sha256,
            pre_instruction_registers=WritePreInstructionRegisters(
                tuple(values)
            ),
        )
    assert session.state == "poisoned"


def test_session_duplicate_stop_poisons_and_cannot_resume() -> None:
    block = _block(writes=False)
    session = WriteTraceProtocolSession(
        session_nonce=NONCE,
        tracee_pid=4242,
    )
    request = _session_begin(session, block)

    with pytest.raises(WriteTraceProtocolError, match="stop out of order"):
        _session_begin(session, block)
    assert session.state == "poisoned"
    with pytest.raises(WriteTraceProtocolError, match="out of order"):
        session.accept_response(answer_write_block_request(request, block), block)


def test_session_rejects_terminal_stop_without_observed_resume() -> None:
    session = WriteTraceProtocolSession(
        session_nonce=NONCE,
        tracee_pid=4242,
    )

    with pytest.raises(WriteTraceProtocolError, match="absent or out of order"):
        session.finish_observed_stop(stopped_rip=0x401000)
    assert session.state == "poisoned"


def test_session_rejects_transcript_when_stop_registers_were_not_bound() -> None:
    block = _block(writes=False)
    session = WriteTraceProtocolSession(session_nonce=NONCE, tracee_pid=4242)
    request = session.begin_stopped_block(
        stopped_rip=block.runtime_start,
        object_index=block.object_index,
        load_bias=block.load_bias,
        virtual_start=block.virtual_start,
        virtual_end=block.virtual_end,
        decoder_request_sha256=block.decoder_request_sha256,
    )
    permit = session.accept_response(
        answer_write_block_request(request, block), block
    )
    session.consume_resume_permit(permit)

    with pytest.raises(WriteTraceProtocolError, match="bound evidence"):
        session.finish_observed_stop(stopped_rip=block.runtime_start)
    assert session.state == "poisoned"


def test_session_rejects_cross_response_and_unconsumed_close() -> None:
    clean = _block(writes=False)
    writing = _block(writes=True)
    session = WriteTraceProtocolSession(
        session_nonce=NONCE,
        tracee_pid=4242,
    )
    request = _session_begin(session, clean)
    foreign_request = _request(writing)
    foreign_response = answer_write_block_request(foreign_request, writing)
    with pytest.raises(WriteTraceProtocolError, match="does not bind"):
        session.accept_response(foreign_response, writing)
    assert session.state == "poisoned"

    session = WriteTraceProtocolSession(
        session_nonce=NONCE,
        tracee_pid=4242,
    )
    request = _session_begin(session, clean)
    session.accept_response(answer_write_block_request(request, clean), clean)
    with pytest.raises(WriteTraceProtocolError, match="absent or out of order"):
        session.finish_observed_stop(stopped_rip=clean.runtime_start)
    assert session.state == "poisoned"


def test_session_resume_permit_is_identity_bound_and_single_use() -> None:
    block = _block(writes=False)
    session = WriteTraceProtocolSession(
        session_nonce=NONCE,
        tracee_pid=4242,
    )
    request = _session_begin(session, block)
    permit = session.accept_response(
        answer_write_block_request(request, block), block
    )
    copied = replace(permit)
    with pytest.raises(WriteTraceProtocolError, match="absent or replayed"):
        session.consume_resume_permit(copied)
    assert session.state == "poisoned"

    session = WriteTraceProtocolSession(
        session_nonce=NONCE,
        tracee_pid=4242,
    )
    request = _session_begin(session, block)
    permit = session.accept_response(
        answer_write_block_request(request, block), block
    )
    session.consume_resume_permit(permit)
    with pytest.raises(WriteTraceProtocolError, match="absent or replayed"):
        session.consume_resume_permit(permit)
    assert session.state == "poisoned"


def test_session_abort_forbids_later_stop() -> None:
    block = _block(writes=False)
    session = WriteTraceProtocolSession(
        session_nonce=NONCE,
        tracee_pid=4242,
    )
    session.abort()
    with pytest.raises(WriteTraceProtocolError, match="stop out of order"):
        _session_begin(session, block)
    assert session.resume_count == 0
