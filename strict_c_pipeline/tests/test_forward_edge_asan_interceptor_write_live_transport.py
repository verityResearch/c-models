"""Tests for the held _Driver selective write-block exchange."""

from __future__ import annotations

from collections import deque
import time

import pytest

from src.verification import forward_edge_live_transport as live_transport
from src.verification.forward_edge_asan_interceptor_write_protocol import (
    GENESIS_SHA256,
    PRE_INSTRUCTION_REGISTER_NAMES,
    WriteBlockResponse,
    WriteTraceProtocolSession,
    encode_write_trace_frame,
    make_write_block_request,
    parse_write_trace_frame,
)
from test_forward_edge_asan_interceptor_write_protocol import (
    NONCE,
    _MonitorPlan,
    _block,
)
from test_forward_edge_asan_counted_loop import (
    _allocator_append_block,
    _block as _counted_loop_block,
    _loader_cycle_block,
)
from test_forward_edge_asan_loader_entry_block import (
    _block as _loader_entry_block,
    _prologue_block as _loader_prologue_block,
    _table_write_block as _loader_table_write_block,
)


PLAN_SHA256 = "b" * 64
VERSION = "v5d9r"


def _outer_frame(sequence: int, kind: str, *fields: str) -> bytes:
    return (
        "\t".join((
            kind,
            VERSION,
            NONCE,
            PLAN_SHA256,
            f"{sequence:016x}",
            *fields,
        )) + "\n"
    ).encode("ascii")


class Transport:
    def __init__(
        self,
        incoming: list[bytes],
        *,
        fail_write: bool = False,
    ) -> None:
        self.incoming = deque(incoming)
        self.fail_write = fail_write
        self.writes: list[bytes] = []

    def read_line(self, deadline: float) -> bytes:
        assert deadline > time.monotonic()
        return self.incoming.popleft()

    def write(self, payload: bytes, deadline: float) -> None:
        assert deadline > time.monotonic()
        self.writes.append(payload)
        if self.fail_write:
            raise OSError("injected response write failure")


def _request(block):
    return make_write_block_request(
        session_nonce=NONCE,
        sequence=1,
        tracee_pid=4242,
        stopped_rip=block.runtime_start,
        object_index=block.object_index,
        load_bias=block.load_bias,
        virtual_start=block.virtual_start,
        virtual_end=block.virtual_end,
        decoder_request_sha256=block.decoder_request_sha256,
        previous_transition_sha256=GENESIS_SHA256,
    )


def _driver(transport: Transport):
    return live_transport._Driver(
        transport,
        nonce=NONCE,
        plan_sha256=PLAN_SHA256,
        version=VERSION,
        deadline=time.monotonic() + 5.0,
        clock=time.monotonic,
    )


def test_driver_exchange_emits_only_resume_bearing_bound_response() -> None:
    # The legacy framed exchange has no register carrier, so only a store-free
    # current instruction can be resumed. Compact held-stop exchange tests
    # cover authenticated register-bound writes below.
    block = _block(writes=False)
    request = _request(block)
    transport = Transport([
        _outer_frame(
            0,
            "WRITE_BLOCK_REQUEST",
            encode_write_trace_frame(request).hex(),
        ),
    ])
    driver = _driver(transport)
    session = WriteTraceProtocolSession(
        session_nonce=NONCE,
        tracee_pid=4242,
    )
    deadlines: list[float] = []

    permit = live_transport._exchange_asan_write_block(
        driver,
        session,
        lambda observed, deadline: (
            deadlines.append(deadline),
            block,
        )[1],
    )

    assert driver.resume_commands == 1
    assert session.state == "awaiting_next_stop"
    assert session.resume_count == 1
    assert deadlines and deadlines[0] > time.monotonic()
    assert len(transport.writes) == 1
    fields = transport.writes[0].decode("ascii").rstrip("\n").split("\t")
    assert fields[:5] == [
        "WRITE_BLOCK_RESPONSE",
        VERSION,
        NONCE,
        PLAN_SHA256,
        "0000000000000001",
    ]
    response = parse_write_trace_frame(bytes.fromhex(fields[5]))
    assert type(response) is WriteBlockResponse
    assert response.request_sha256 == request.request_sha256
    assert fields[6] == permit.transition_sha256


def test_driver_exchange_rejects_replayed_first_request() -> None:
    block = _block(writes=False)
    request = _request(block)
    session = WriteTraceProtocolSession(
        session_nonce=NONCE,
        tracee_pid=4242,
    )
    first_transport = Transport([
        _outer_frame(
            0,
            "WRITE_BLOCK_REQUEST",
            encode_write_trace_frame(request).hex(),
        ),
    ])
    live_transport._exchange_asan_write_block(
        _driver(first_transport),
        session,
        lambda _request, _deadline: block,
    )

    replay_transport = Transport([
        _outer_frame(
            0,
            "WRITE_BLOCK_REQUEST",
            encode_write_trace_frame(request).hex(),
        ),
    ])
    with pytest.raises(
        live_transport.LiveTraceTransportError,
        match="session chain",
    ):
        live_transport._exchange_asan_write_block(
            _driver(replay_transport),
            session,
            lambda _request, _deadline: block,
        )
    assert session.state == "poisoned"
    assert replay_transport.writes == []


def test_driver_exchange_rejects_cross_object_decoder_result() -> None:
    clean = _block(writes=False)
    foreign = _block(writes=True)
    request = _request(clean)
    transport = Transport([
        _outer_frame(
            0,
            "WRITE_BLOCK_REQUEST",
            encode_write_trace_frame(request).hex(),
        ),
    ])
    session = WriteTraceProtocolSession(
        session_nonce=NONCE,
        tracee_pid=4242,
    )

    with pytest.raises(
        live_transport.LiveTraceTransportError,
        match="response differs",
    ):
        live_transport._exchange_asan_write_block(
            _driver(transport),
            session,
            lambda _request, _deadline: foreign,
        )
    assert session.state == "poisoned"
    assert transport.writes == []


def test_driver_exchange_write_failure_poisons_owner() -> None:
    block = _block(writes=False)
    request = _request(block)
    transport = Transport(
        [
            _outer_frame(
                0,
                "WRITE_BLOCK_REQUEST",
                encode_write_trace_frame(request).hex(),
            ),
        ],
        fail_write=True,
    )
    session = WriteTraceProtocolSession(
        session_nonce=NONCE,
        tracee_pid=4242,
    )

    driver = _driver(transport)
    with pytest.raises(
        live_transport.LiveTraceTransportError,
        match="injected response write failure",
    ):
        live_transport._exchange_asan_write_block(
            driver,
            session,
            lambda _request, _deadline: block,
        )
    assert session.state == "poisoned"
    assert driver.poisoned is True


@pytest.mark.parametrize(
    "payload",
    (
        b"not-json\n",
        b"[]\n",
        b"x" * 4097,
    ),
)
def test_driver_exchange_rejects_malformed_inner_frame(payload: bytes) -> None:
    transport = Transport([
        _outer_frame(0, "WRITE_BLOCK_REQUEST", payload.hex()),
    ])
    session = WriteTraceProtocolSession(
        session_nonce=NONCE,
        tracee_pid=4242,
    )

    with pytest.raises(live_transport.LiveTraceTransportError):
        live_transport._exchange_asan_write_block(
            _driver(transport),
            session,
            lambda _request, _deadline: _block(writes=False),
        )
    assert session.state == "poisoned"
    assert transport.writes == []


def _compact_stop(block, *overrides: str) -> bytes:
    registers = ["0"] * len(PRE_INSTRUCTION_REGISTER_NAMES)
    registers[PRE_INSTRUCTION_REGISTER_NAMES.index("rip")] = (
        f"{block.runtime_start:x}"
    )
    registers[PRE_INSTRUCTION_REGISTER_NAMES.index("rsp")] = "700000001000"
    registers[PRE_INSTRUCTION_REGISTER_NAMES.index("rbx")] = "700000002000"
    registers[PRE_INSTRUCTION_REGISTER_NAMES.index("rdi")] = "700000003000"
    identity = overrides or (
        f"{4242:x}",
        f"{block.runtime_start:x}",
        f"{block.object_index:x}",
        f"{block.load_bias:x}",
    )
    return _outer_frame(0, "WRITE_BLOCK_STOP", *identity, *registers)


def _resolve(block):
    return lambda _rip, _object, load_bias, _deadline: (
        load_bias,
        block.virtual_start,
        block.virtual_end,
        block.decoder_request_sha256,
    )


def _counted_loop_stop(block) -> bytes:
    registers = ["0"] * len(PRE_INSTRUCTION_REGISTER_NAMES)
    registers[PRE_INSTRUCTION_REGISTER_NAMES.index("rax")] = "b00000"
    registers[PRE_INSTRUCTION_REGISTER_NAMES.index("r8")] = "b01000"
    registers[PRE_INSTRUCTION_REGISTER_NAMES.index("rip")] = (
        f"{block.runtime_start:x}"
    )
    return _outer_frame(
        0,
        "WRITE_BLOCK_STOP",
        f"{4242:x}",
        f"{block.runtime_start:x}",
        f"{block.object_index:x}",
        f"{block.load_bias:x}",
        *registers,
    )


def _allocator_append_stop(block) -> bytes:
    registers = ["0"] * len(PRE_INSTRUCTION_REGISTER_NAMES)
    for name, value in {
        "rbx": 0x7FFEFE40,
        "r8": 0x7FFF0000,
        "rdx": 0xB00000,
        "r14": 48,
        "rip": block.runtime_start,
    }.items():
        registers[PRE_INSTRUCTION_REGISTER_NAMES.index(name)] = f"{value:x}"
    return _outer_frame(
        0,
        "WRITE_BLOCK_STOP",
        f"{4242:x}",
        f"{block.runtime_start:x}",
        f"{block.object_index:x}",
        f"{block.load_bias:x}",
        *registers,
    )


def _observed_cycle_stop(
    block, *, rbp: int = 0x7FFF0000, rsp: int = 0x7FFEFF00,
) -> bytes:
    registers = ["0"] * len(PRE_INSTRUCTION_REGISTER_NAMES)
    for name, value in {
        "rbp": rbp,
        "rsp": rsp,
        "r13": 0x710000,
        "rip": block.runtime_start,
    }.items():
        registers[PRE_INSTRUCTION_REGISTER_NAMES.index(name)] = f"{value:x}"
    return _outer_frame(
        0,
        "WRITE_BLOCK_STOP",
        f"{4242:x}",
        f"{block.runtime_start:x}",
        f"{block.object_index:x}",
        f"{block.load_bias:x}",
        *registers,
    )


def _loader_entry_stop(block) -> bytes:
    registers = ["0"] * len(PRE_INSTRUCTION_REGISTER_NAMES)
    for name, value in {
        "rbp": 0x700000004000,
        "rbx": 0x700000002000,
        "rip": block.runtime_start,
    }.items():
        registers[PRE_INSTRUCTION_REGISTER_NAMES.index(name)] = f"{value:x}"
    return _outer_frame(
        0,
        "WRITE_BLOCK_STOP",
        f"{4242:x}",
        f"{block.runtime_start:x}",
        f"{block.object_index:x}",
        f"{block.load_bias:x}",
        *registers,
    )


def _loader_prologue_stop(block) -> bytes:
    registers = ["0"] * len(PRE_INSTRUCTION_REGISTER_NAMES)
    for name, value in {
        "rsp": 0x700000004000,
        "rip": block.runtime_start,
    }.items():
        registers[PRE_INSTRUCTION_REGISTER_NAMES.index(name)] = f"{value:x}"
    return _outer_frame(
        0,
        "WRITE_BLOCK_STOP",
        f"{4242:x}",
        f"{block.runtime_start:x}",
        f"{block.object_index:x}",
        f"{block.load_bias:x}",
        *registers,
    )


def _loader_table_write_stop(
    block, *, write_address: int = 0x700000005000,
) -> bytes:
    registers = ["0"] * len(PRE_INSTRUCTION_REGISTER_NAMES)
    for name, value in {
        "rax": write_address,
        "rip": block.runtime_start,
    }.items():
        registers[PRE_INSTRUCTION_REGISTER_NAMES.index(name)] = f"{value:x}"
    return _outer_frame(
        0,
        "WRITE_BLOCK_STOP",
        f"{4242:x}",
        f"{block.runtime_start:x}",
        f"{block.object_index:x}",
        f"{block.load_bias:x}",
        *registers,
    )


def test_compact_c_stop_bridge_returns_c_validatable_resume_fields() -> None:
    block = _block(writes=True)
    transport = Transport([_compact_stop(block)])
    driver = _driver(transport)
    session = WriteTraceProtocolSession(
        session_nonce=NONCE,
        tracee_pid=4242,
    )

    permit = live_transport._exchange_asan_write_stop(
        driver,
        session,
        _resolve(block),
        lambda _request, _deadline: block,
    )

    fields = transport.writes[0].decode("ascii").rstrip("\n").split("\t")
    assert fields[:5] == [
        "WRITE_BLOCK_RESPONSE",
        VERSION,
        NONCE,
        PLAN_SHA256,
        "0000000000000001",
    ]
    assert fields[5:11] == [
        "single_step",
        f"{block.runtime_start:x}",
        f"{block.runtime_end:x}",
        permit.request_sha256,
        permit.response_sha256,
        permit.transition_sha256,
    ]
    response = parse_write_trace_frame(bytes.fromhex(fields[11]))
    assert type(response) is WriteBlockResponse
    assert response.resume_mode == "single_step"
    assert driver.resume_commands == 1
    assert session.state == "awaiting_next_stop"


def test_compact_bridge_requires_bound_nonstack_watchpoint_for_stack_fast_path(
) -> None:
    block = _block(writes=True, stack_writes_only=True)
    conservative_transport = Transport([_compact_stop(block)])
    accelerated_transport = Transport([_compact_stop(block)])

    live_transport._exchange_asan_write_stop(
        _driver(conservative_transport),
        WriteTraceProtocolSession(session_nonce=NONCE, tracee_pid=4242),
        _resolve(block),
        lambda _request, _deadline: block,
    )
    live_transport._exchange_asan_write_stop(
        _driver(accelerated_transport),
        WriteTraceProtocolSession(session_nonce=NONCE, tracee_pid=4242),
        _resolve(block),
        lambda _request, _deadline: block,
        stack_only_nonstack_watchpoint_bound=True,
    )

    conservative = conservative_transport.writes[0].decode("ascii").split("\t")
    accelerated = accelerated_transport.writes[0].decode("ascii").split("\t")
    assert conservative[5] == "single_step"
    assert accelerated[5] == "single_block"


def test_compact_bridge_uses_exact_disjoint_block_certificate() -> None:
    block = _block(writes=True)
    transport = Transport([_compact_stop(block)])
    session = WriteTraceProtocolSession(
        session_nonce=NONCE,
        tracee_pid=4242,
        monitor_plan=_MonitorPlan(),
        whole_interval_bound=True,
    )

    live_transport._exchange_asan_write_stop(
        _driver(transport),
        session,
        _resolve(block),
        lambda _request, _deadline: block,
        stack_only_nonstack_watchpoint_bound=True,
    )

    fields = transport.writes[0].decode("ascii").split("\t")
    response = parse_write_trace_frame(bytes.fromhex(fields[11]))
    assert type(response) is WriteBlockResponse
    assert fields[5] == "single_block"
    assert response.disjoint_certificate_sha256 is not None
    assert session._transitions[0][5] is not None


def test_compact_bridge_uses_pinned_prewatch_disjoint_certificate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    block = _block(writes=True)
    transport = Transport([_compact_stop(block)])
    session = WriteTraceProtocolSession(
        session_nonce=NONCE,
        tracee_pid=4242,
        monitor_plan=_MonitorPlan(),
        whole_interval_bound=True,
    )
    monkeypatch.setattr(
        live_transport._asan_loader_entry_block_module,
        "is_loader_entry_prewatch_disjoint_candidate",
        lambda observed: observed is block,
    )

    live_transport._exchange_asan_write_stop(
        _driver(transport),
        session,
        _resolve(block),
        lambda _request, _deadline: block,
    )

    fields = transport.writes[0].decode("ascii").split("\t")
    response = parse_write_trace_frame(bytes.fromhex(fields[11]))
    assert type(response) is WriteBlockResponse
    assert fields[5] == "single_block"
    assert response.disjoint_certificate_sha256 is not None
    assert session._transitions[0][5] is not None


def test_exact_loader_entry_uses_prewatch_disjoint_certificate() -> None:
    block = _loader_entry_block()
    transport = Transport([_loader_entry_stop(block)])
    session = WriteTraceProtocolSession(
        session_nonce=NONCE,
        tracee_pid=4242,
        monitor_plan=_MonitorPlan(),
        whole_interval_bound=True,
    )

    live_transport._exchange_asan_write_stop(
        _driver(transport),
        session,
        _resolve(block),
        lambda _request, _deadline: block,
    )

    fields = transport.writes[0].decode("ascii").split("\t")
    response = parse_write_trace_frame(bytes.fromhex(fields[11]))
    certificate = session._transitions[0][5]
    assert type(response) is WriteBlockResponse
    assert fields[5] == "single_block"
    assert response.disjoint_certificate_sha256 is not None
    assert tuple(
        (row.write_start, row.write_end) for row in certificate.footprints
    ) == (
        (0x700000003F70, 0x700000003F78),
        (0x700000003F80, 0x700000003F88),
    )


def test_exact_loader_prologue_uses_prewatch_disjoint_certificate() -> None:
    block = _loader_prologue_block()
    transport = Transport([_loader_prologue_stop(block)])
    session = WriteTraceProtocolSession(
        session_nonce=NONCE,
        tracee_pid=4242,
        monitor_plan=_MonitorPlan(),
        whole_interval_bound=True,
    )

    live_transport._exchange_asan_write_stop(
        _driver(transport),
        session,
        _resolve(block),
        lambda _request, _deadline: block,
    )

    fields = transport.writes[0].decode("ascii").split("\t")
    response = parse_write_trace_frame(bytes.fromhex(fields[11]))
    certificate = session._transitions[0][5]
    assert type(response) is WriteBlockResponse
    assert fields[5] == "single_block"
    assert response.disjoint_certificate_sha256 is not None
    assert tuple(
        (row.write_start, row.write_end) for row in certificate.footprints
    ) == (
        (0x700000003FF8, 0x700000004000),
        (0x700000003FF0, 0x700000003FF8),
        (0x700000003FE8, 0x700000003FF0),
        (0x700000003FE0, 0x700000003FE8),
        (0x700000003FD8, 0x700000003FE0),
        (0x700000003FD0, 0x700000003FD8),
        (0x700000003FB0, 0x700000003FB8),
        (0x700000003F78, 0x700000003F80),
        (0x700000003FA0, 0x700000003FA8),
        (0x700000003F80, 0x700000003F88),
        (0x700000003FA8, 0x700000003FAC),
        (0x700000003F98, 0x700000003F9C),
        (0x700000003F90, 0x700000003F94),
    )


def test_exact_loader_table_write_uses_prewatch_disjoint_certificate() -> None:
    block = _loader_table_write_block()
    transport = Transport([_loader_table_write_stop(block)])
    session = WriteTraceProtocolSession(
        session_nonce=NONCE,
        tracee_pid=4242,
        monitor_plan=_MonitorPlan(),
        whole_interval_bound=True,
    )

    live_transport._exchange_asan_write_stop(
        _driver(transport),
        session,
        _resolve(block),
        lambda _request, _deadline: block,
    )

    fields = transport.writes[0].decode("ascii").split("\t")
    response = parse_write_trace_frame(bytes.fromhex(fields[11]))
    certificate = session._transitions[0][5]
    assert type(response) is WriteBlockResponse
    assert fields[5] == "single_block"
    assert response.disjoint_certificate_sha256 is not None
    assert tuple(
        (row.write_start, row.write_end) for row in certificate.footprints
    ) == ((0x700000005000, 0x700000005008),)


def test_loader_table_write_overlap_retains_single_step() -> None:
    block = _loader_table_write_block()
    transport = Transport([
        _loader_table_write_stop(block, write_address=0xA80000),
    ])
    session = WriteTraceProtocolSession(
        session_nonce=NONCE,
        tracee_pid=4242,
        monitor_plan=_MonitorPlan(),
        whole_interval_bound=True,
    )

    live_transport._exchange_asan_write_stop(
        _driver(transport),
        session,
        _resolve(block),
        lambda _request, _deadline: block,
    )

    fields = transport.writes[0].decode("ascii").split("\t")
    response = parse_write_trace_frame(bytes.fromhex(fields[11]))
    assert type(response) is WriteBlockResponse
    assert fields[5] == "single_step"
    assert response.disjoint_certificate_sha256 is None
    assert session._transitions[0][5] is not None

def test_compact_bridge_uses_counted_loop_before_watchpoints_are_bound() -> None:
    block = _counted_loop_block()
    transport = Transport([_counted_loop_stop(block)])
    session = WriteTraceProtocolSession(
        session_nonce=NONCE,
        tracee_pid=4242,
        monitor_plan=_MonitorPlan(),
        whole_interval_bound=True,
    )

    live_transport._exchange_asan_write_stop(
        _driver(transport),
        session,
        _resolve(block),
        lambda _request, _deadline: block,
    )

    fields = transport.writes[0].decode("ascii").split("\t")
    response = parse_write_trace_frame(bytes.fromhex(fields[11]))
    assert type(response) is WriteBlockResponse
    assert fields[5] == "counted_loop"
    assert response.counted_loop_certificate_sha256 is not None
    assert session._transitions[0][5] is not None


def test_compact_bridge_uses_exact_observed_cycle_before_watchpoints_bound() -> None:
    block = _loader_cycle_block()
    transport = Transport([_observed_cycle_stop(block)])
    session = WriteTraceProtocolSession(
        session_nonce=NONCE,
        tracee_pid=4242,
        monitor_plan=_MonitorPlan(),
        whole_interval_bound=True,
    )

    live_transport._exchange_asan_write_stop(
        _driver(transport),
        session,
        _resolve(block),
        lambda _request, _deadline: block,
    )

    fields = transport.writes[0].decode("ascii").split("\t")
    response = parse_write_trace_frame(bytes.fromhex(fields[11]))
    assert type(response) is WriteBlockResponse
    assert fields[5] == "observed_cycle"
    assert response.observed_cycle_certificate_sha256 is not None
    assert session._transitions[0][5] is not None


def test_compact_bridge_reports_first_observed_cycle_rejection(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    block = _loader_cycle_block()
    transport = Transport([_observed_cycle_stop(block)])
    driver = _driver(transport)
    session = WriteTraceProtocolSession(
        session_nonce=NONCE,
        tracee_pid=4242,
        monitor_plan=_MonitorPlan(),
        whole_interval_bound=True,
    )
    monkeypatch.setattr(
        live_transport._asan_observed_cycle_module,
        "asan_observed_cycle_candidate_rejection",
        lambda _block: "virtual_end",
    )

    live_transport._exchange_asan_write_stop(
        driver,
        session,
        _resolve(block),
        lambda _request, _deadline: block,
    )

    assert driver.observed_cycle_unavailable_reason == "virtual_end"
    assert capsys.readouterr().err == (
        "asan_write_protocol=observed_cycle_unavailable"
        " reason=virtual_end\n"
    )


def test_compact_bridge_reports_observed_cycle_certificate_rejection(
    capsys: pytest.CaptureFixture[str],
) -> None:
    block = _loader_cycle_block()
    transport = Transport([_observed_cycle_stop(
        block, rbp=0x80000000, rsp=0x7FFE0000,
    )])
    driver = _driver(transport)
    session = WriteTraceProtocolSession(
        session_nonce=NONCE,
        tracee_pid=4242,
        monitor_plan=_MonitorPlan(),
        whole_interval_bound=True,
    )

    live_transport._exchange_asan_write_stop(
        driver,
        session,
        _resolve(block),
        lambda _request, _deadline: block,
    )

    assert driver.observed_cycle_unavailable_reason == (
        "certificate_stack_distance"
    )
    assert capsys.readouterr().err == (
        "asan_write_protocol=observed_cycle_unavailable"
        " reason=certificate_stack_distance\n"
    )


def test_compact_bridge_binds_allocator_append_live_memory() -> None:
    block = _allocator_append_block()
    transport = Transport([
        _allocator_append_stop(block),
        _outer_frame(2, "MEM", "b00008", "8", "0100000000000000"),
    ])
    session = WriteTraceProtocolSession(
        session_nonce=NONCE,
        tracee_pid=4242,
        monitor_plan=_MonitorPlan(),
        whole_interval_bound=True,
    )

    live_transport._exchange_asan_write_stop(
        _driver(transport),
        session,
        _resolve(block),
        lambda _request, _deadline: block,
    )

    read_fields = transport.writes[0].decode("ascii").split("\t")
    response_fields = transport.writes[1].decode("ascii").split("\t")
    response = parse_write_trace_frame(bytes.fromhex(response_fields[11]))
    assert read_fields[0] == "READ"
    assert read_fields[5:7] == ["b00008", "8\n"]
    assert response_fields[5] == "counted_loop"
    assert response.runtime_end == 0x4D07F6
    certificate = session._transitions[0][5]
    assert certificate is not None
    assert certificate.entry_memory_hex == "0100000000000000"


@pytest.mark.parametrize(
    "fields,match",
    (
        ((f"{4242:x}", "01", "0", "0"), "canonical lowercase hex"),
        ((f"{4242:x}", "1", "40", "0"), "hard capacity"),
    ),
)
def test_compact_c_stop_bridge_rejects_noncanonical_stop(
    fields: tuple[str, ...],
    match: str,
) -> None:
    transport = Transport([_compact_stop(_block(writes=False), *fields)])
    driver = _driver(transport)
    session = WriteTraceProtocolSession(
        session_nonce=NONCE,
        tracee_pid=4242,
    )

    with pytest.raises(live_transport.LiveTraceTransportError, match=match):
        live_transport._exchange_asan_write_stop(
            driver,
            session,
            _resolve(_block(writes=False)),
            lambda _request, _deadline: _block(writes=False),
        )
    assert driver.poisoned is True
    assert session.state == "poisoned"
    assert transport.writes == []


def test_compact_c_stop_bridge_rejects_foreign_block_without_resume() -> None:
    block = _block(writes=False)
    transport = Transport([_compact_stop(block)])
    driver = _driver(transport)
    session = WriteTraceProtocolSession(
        session_nonce=NONCE,
        tracee_pid=4242,
    )

    with pytest.raises(
        live_transport.LiveTraceTransportError,
        match="response differs",
    ):
        live_transport._exchange_asan_write_stop(
            driver,
            session,
            _resolve(block),
            lambda _request, _deadline: _block(writes=True),
        )
    assert driver.resume_commands == 0
    assert driver.poisoned is True
    assert session.state == "poisoned"


def test_compact_c_stop_bridge_rejects_foreign_tracee_pid() -> None:
    block = _block(writes=False)
    transport = Transport([
        _compact_stop(
            block,
            f"{4243:x}",
            f"{block.runtime_start:x}",
            "0",
            f"{block.load_bias:x}",
        )
    ])
    driver = _driver(transport)
    session = WriteTraceProtocolSession(
        session_nonce=NONCE,
        tracee_pid=4242,
    )

    with pytest.raises(
        live_transport.LiveTraceTransportError,
        match="tracee PID differs",
    ):
        live_transport._exchange_asan_write_stop(
            driver,
            session,
            _resolve(block),
            lambda _request, _deadline: block,
        )
    assert driver.resume_commands == 0
    assert driver.poisoned is True
    assert session.state == "poisoned"


def test_compact_c_stop_bridge_rejects_resolver_bias_substitution() -> None:
    block = _block(writes=False)
    transport = Transport([_compact_stop(block)])
    driver = _driver(transport)
    session = WriteTraceProtocolSession(
        session_nonce=NONCE,
        tracee_pid=4242,
    )

    with pytest.raises(
        live_transport.LiveTraceTransportError,
        match="resolver changed current load bias",
    ):
        live_transport._exchange_asan_write_stop(
            driver,
            session,
            lambda _rip, _object, bias, _deadline: (
                bias + 0x1000,
                block.virtual_start,
                block.virtual_end,
                block.decoder_request_sha256,
            ),
            lambda _request, _deadline: block,
        )
    assert driver.resume_commands == 0
    assert driver.poisoned is True
    assert session.state == "poisoned"


@pytest.mark.parametrize(
    "resolved",
    (
        None,
        (0, 1, 2),
        (0, 1, 2, "A" * 64),
        ("0", 1, 2, "a" * 64),
    ),
)
def test_compact_c_stop_bridge_rejects_malformed_resolver_result(
    resolved: object,
) -> None:
    block = _block(writes=False)
    transport = Transport([_compact_stop(block)])
    driver = _driver(transport)
    session = WriteTraceProtocolSession(
        session_nonce=NONCE,
        tracee_pid=4242,
    )

    with pytest.raises(live_transport.LiveTraceTransportError):
        live_transport._exchange_asan_write_stop(
            driver,
            session,
            lambda _rip, _object, _bias, _deadline: resolved,
            lambda _request, _deadline: block,
        )
    assert driver.resume_commands == 0
    assert driver.poisoned is True
    assert session.state == "poisoned"
