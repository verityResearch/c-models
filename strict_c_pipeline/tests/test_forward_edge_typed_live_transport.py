"""Focused host-bridge tests for the isolated v5d8h typed collector path."""

from __future__ import annotations

from collections import deque
from dataclasses import fields
import hashlib
import inspect
from pathlib import Path
import subprocess
import sys
import types

import pytest

from src.verification import forward_edge_live_parent as live_parent
from src.verification import forward_edge_live_transport as live_transport
from src.verification import forward_edge_typed_collector_trace as typed_trace
from src.verification.forward_edge_live_transport import (
    CurrentRunZeroSyscallSessionInputs,
    LiveTraceTransportError,
    ZeroSyscallSessionInputs,
    run_typed_collector_host_bridge,
)
from src.verification.forward_edge_pre_root_syscall import (
    load_phase1d5_pre_root_syscall_policy,
)
from tests.test_forward_edge_collector_session import (
    LIBC_BIAS,
    LIBC_START,
    ORDERED,
    snapshot as fixed_snapshot,
)
from tests.test_forward_edge_live_parent import (
    held,
    launcher,
    phase1d5_plan,
    plan_for,
)
from tests.test_forward_edge_typed_collector_trace import (
    _initial_stop,
    _typed_snapshot,
)


NONCE = "0123456789abcdef0123456789abcdef"
PARENT_PID = 900
PARENT_START = 12345


def _current_run_inputs() -> CurrentRunZeroSyscallSessionInputs:
    policy = load_phase1d5_pre_root_syscall_policy()
    return CurrentRunZeroSyscallSessionInputs(
        policy.metadata["trace_all_launcher_sha256"],
        policy,
        "f" * 64,
    )


def test_current_run_inputs_keep_their_policy_module_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy = load_phase1d5_pre_root_syscall_policy()
    replacement = types.ModuleType(
        "src.verification.forward_edge_pre_root_syscall"
    )
    replacement.PreRootSyscallPolicy = type(
        "PreRootSyscallPolicy", (), {},
    )
    monkeypatch.setitem(sys.modules, replacement.__name__, replacement)

    inputs = CurrentRunZeroSyscallSessionInputs(
        policy.metadata["trace_all_launcher_sha256"],
        policy,
        "f" * 64,
    )

    assert inputs.pre_root_policy is policy


def test_typed_dependencies_survive_src_graph_eviction() -> None:
    repo = Path(__file__).resolve().parents[2]
    strict = repo / "strict_c_pipeline"
    script = f"""
import sys
sys.path.insert(0, {str(strict)!r})
from src.verification import forward_edge_live_transport as transport
from src.verification.forward_edge_pre_root_syscall import load_phase1d5_pre_root_syscall_policy
from tests.test_forward_edge_typed_collector_trace import _typed_snapshot

snapshot = _typed_snapshot()
instructions, _effects, blocks, _programs = snapshot.typed_trace_components()
policy = load_phase1d5_pre_root_syscall_policy()
import star_loop

inputs = transport.CurrentRunZeroSyscallSessionInputs(
    policy.metadata["trace_all_launcher_sha256"], policy, "f" * 64
)
transport._preflight_typed_bridge(
    blocks, instructions, blocks[0].start_rip, 1228
)
assert inputs.pre_root_policy is policy
assert type(snapshot) is transport._collector_session_module.CollectorSessionSnapshot
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repo,
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr


def _retarget_launcher(plan, launcher_sha256: str):
    """Retarget a held test plan to the production launcher digest."""
    values = {
        item.name: getattr(plan, item.name)
        for item in fields(plan)
        if item.init
    }
    values["launcher_sha256"] = launcher_sha256
    payload = {
        name: values[name]
        for name in inspect.signature(live_parent._plan_payload).parameters
    }
    object.__setattr__(plan, "launcher_sha256", launcher_sha256)
    object.__setattr__(
        plan,
        "plan_sha256",
        hashlib.sha256(live_parent._plan_payload(**payload)).hexdigest(),
    )
    plan.attest_integrity()
    return plan


@pytest.fixture
def bridge_plan(held, launcher, monkeypatch: pytest.MonkeyPatch):
    inputs = _current_run_inputs()
    plan = _retarget_launcher(
        phase1d5_plan(plan_for(held, launcher)),
        inputs.trace_all_launcher_sha256,
    )
    calls: list[object] = []
    monkeypatch.setattr(
        live_transport,
        "attest_launcher",
        lambda candidate: calls.append(candidate),
    )
    return plan, calls


class TypedParentTransport:
    """Interactive fixed-shape parent model; it never chooses ticket mode."""

    def __init__(
        self,
        snapshot,
        plan,
        *,
        corrupt_resume: int | None = None,
        parent_pid: int = PARENT_PID,
        tracee_start_delta: int = 0,
        bound_ssp_available: bool = True,
        pre_ssp_unavailable_at: int | None = None,
        post_ssp_unavailable_at: int | None = None,
        tamper_request_at: int | None = None,
        repeat_capture_at: int | None = None,
        tamper_stop_capture_at: int | None = None,
        cleanup: tuple[str, str, str, str] = ("1", "1", "1", "1"),
    ) -> None:
        self.snapshot = snapshot
        self.plan = plan
        self.current = _initial_stop(snapshot)
        self.corrupt_resume = corrupt_resume
        self.parent_pid = parent_pid
        self.tracee_start_delta = tracee_start_delta
        self.bound_ssp_available = bound_ssp_available
        self.pre_ssp_unavailable_at = pre_ssp_unavailable_at
        self.post_ssp_unavailable_at = post_ssp_unavailable_at
        self.tamper_request_at = tamper_request_at
        self.repeat_capture_at = repeat_capture_at
        self.tamper_stop_capture_at = tamper_stop_capture_at
        self.cleanup = cleanup
        self.resume_count = 0
        self.capture_tokens: list[str] = []
        self.incoming: deque[bytes] = deque()
        self.writes: list[tuple[str, tuple[str, ...]]] = []
        self.aborted = False

    def _frame(self, sequence: int, kind: str, *frame_fields: str) -> bytes:
        return (
            "\t".join((
                kind,
                "v5d8h",
                NONCE,
                self.plan.plan_sha256,
                f"{sequence:016x}",
                *frame_fields,
            ))
            + "\n"
        ).encode("ascii")

    def _gprs(self) -> tuple[str, ...]:
        values = {name: 0 for name in live_transport._TYPED_GPR_NAMES}
        values["rsp"] = self.current.rsp
        values["rbp"] = 0xB000
        return tuple(
            f"{values[name]:x}" for name in live_transport._TYPED_GPR_NAMES
        )

    def _memory(self, address: int, size: int) -> bytes:
        dynamic = LIBC_BIAS + LIBC_START.virtual_address
        code = {
            ORDERED.root_entry_rip: ORDERED.root_block_bytes,
            dynamic: b"\xc9",
            dynamic + 1: b"\xc3",
            ORDERED.root_return_rip: b"\xf4",
        }
        if address in code and size == len(code[address]):
            return code[address]
        if size == 8:
            return ORDERED.root_return_rip.to_bytes(8, "little")
        raise AssertionError(f"unexpected modeled memory read {address:#x}+{size}")

    def write(self, payload: bytes, _deadline: float) -> None:
        frame = payload.decode("ascii").rstrip("\n").split("\t")
        kind = frame[0]
        sequence = int(frame[4], 16)
        body = tuple(frame[5:])
        self.writes.append((kind, body))
        response_sequence = sequence + 1
        if kind == "ABORT":
            self.aborted = True
            return
        if kind == "TYPED_COLLECTOR_BIND":
            bound = list(body[1:])
            bound[1] = f"{int(bound[1], 16) + self.tracee_start_delta:x}"
            if not self.bound_ssp_available:
                bound[-2] = "0"
                bound[-1] = "0"
            self.incoming.append(self._frame(
                response_sequence,
                "TYPED_COLLECTOR_BOUND",
                body[0],
                f"{self.parent_pid:x}",
                f"{PARENT_START:x}",
                *bound,
            ))
        elif kind == "TYPED_COLLECTOR_BOUND_ACK":
            return
        elif kind == "TYPED_COLLECTOR_PRE_REGS":
            echoed = list(body)
            if self.tamper_request_at == self.resume_count:
                echoed[10] = "0" if echoed[10] == "1" else "1"
            capture_token = f"{self.resume_count + 1:032x}"
            if self.repeat_capture_at == self.resume_count:
                capture_token = self.capture_tokens[0]
            self.capture_tokens.append(capture_token)
            unavailable = self.pre_ssp_unavailable_at == self.resume_count
            self.incoming.append(self._frame(
                response_sequence,
                "TYPED_COLLECTOR_REGS",
                *echoed,
                capture_token,
                f"{self.current.tid:x}",
                f"{self.current.rip:x}",
                f"{self.current.rsp:x}",
                "0" if unavailable else f"{self.current.ssp:x}",
                "0" if unavailable else "1",
                *self._gprs(),
            ))
        elif kind == "READ":
            address = int(body[0], 16)
            size = int(body[1], 16)
            data = self._memory(address, size)
            self.incoming.append(self._frame(
                response_sequence,
                "MEM",
                body[0],
                body[1],
                data.hex(),
            ))
        elif kind in {
            "TYPED_COLLECTOR_SINGLEBLOCK",
            "TYPED_COLLECTOR_SINGLESTEP",
        }:
            before_rip = int(body[9], 16)
            dynamic = LIBC_BIAS + LIBC_START.virtual_address
            if before_rip == ORDERED.root_entry_rip:
                after_rip = dynamic
            elif before_rip == dynamic:
                after_rip = dynamic + 1
            elif before_rip == dynamic + 1:
                after_rip = ORDERED.root_return_rip
            else:  # pragma: no cover - fixture invariant
                raise AssertionError(f"unexpected resume RIP {before_rip:#x}")
            after_rsp = int(body[12], 16)
            after_ssp = int(body[13], 16)
            if self.corrupt_resume == self.resume_count:
                after_rsp += 1
            unavailable = self.post_ssp_unavailable_at == self.resume_count
            self.current = typed_trace.TypedCollectorStopState(
                int(body[8], 16),
                after_rip,
                after_rsp,
                0 if unavailable else after_ssp,
                not unavailable,
            )
            mode = (
                typed_trace.RESUME_SINGLE_STEP
                if kind.endswith("SINGLESTEP")
                else typed_trace.RESUME_SINGLE_BLOCK
            )
            stop_capture = body[2]
            if self.tamper_stop_capture_at == self.resume_count:
                stop_capture = "f" * 32
            self.incoming.append(self._frame(
                response_sequence,
                "TYPED_COLLECTOR_STOP",
                body[0],
                body[1],
                stop_capture,
                body[3],
                mode,
                body[5],
                body[6],
                body[7],
                "5",
                "2",
                "0",
                f"{self.current.tid:x}",
                f"{self.current.rip:x}",
                f"{self.current.rsp:x}",
                f"{self.current.ssp:x}",
                "0" if unavailable else "1",
                *self._gprs(),
            ))
            self.resume_count += 1
        elif kind == "TYPED_COLLECTOR_FINISH":
            self.incoming.append(self._frame(
                response_sequence,
                "TYPED_COLLECTOR_FINISHED",
                *body,
                *self.cleanup,
            ))
        else:  # pragma: no cover - catches accidental protocol expansion
            raise AssertionError(f"unexpected command {kind}")

    def read_line(self, _deadline: float) -> bytes:
        return self.incoming.popleft()


def _run(snapshot, parent, plan, **kwargs):
    return run_typed_collector_host_bridge(
        snapshot,
        _initial_stop(snapshot),
        parent,
        nonce=NONCE,
        plan=plan,
        current_run_inputs=_current_run_inputs(),
        clock=lambda: 0.0,
        **kwargs,
    )


def test_v5d8h_binds_requests_replays_and_proves_cleanup(bridge_plan) -> None:
    plan, launcher_calls = bridge_plan
    snapshot = _typed_snapshot()
    parent = TypedParentTransport(snapshot, plan)

    result = _run(snapshot, parent, plan)

    resumes = [
        fields for kind, fields in parent.writes
        if kind.startswith("TYPED_COLLECTOR_SINGLE")
    ]
    assert [fields[7] for fields in resumes] == ["1", "0", "1"]
    assert [fields[2] for fields in resumes] == parent.capture_tokens
    assert result.singleblock_count == 1
    assert result.singlestep_count == 2
    assert result.trace_result.resume_count == 3
    assert result.trace_result.completed_block_count == 2
    assert len(result.replay_evidence) == 3
    assert result.terminal_live_bytes == b"\xf4"
    assert result.cleanup_evidence == live_transport.LiveTraceCleanupEvidence(
        True, True, True, True
    )
    assert result.parent_transport_bound is True
    assert result.gap_free_history is False
    assert result.confinement_complete is False
    assert result.non_authoritative is True
    assert result.verifier_authority is False
    assert result.rollout_authority is False
    assert result.parent_pid == PARENT_PID
    assert result.parent_start_time_ticks == PARENT_START
    assert launcher_calls == [plan, plan]


def test_v5d8h_existing_driver_uses_effective_current_run_identity(
    bridge_plan,
) -> None:
    plan, launcher_calls = bridge_plan
    snapshot = _typed_snapshot()
    parent = TypedParentTransport(snapshot, plan)
    current = _current_run_inputs()
    effective = ZeroSyscallSessionInputs(
        current.trace_all_launcher_sha256,
        current.pre_root_policy.policy_sha256,
        "e" * 64,
        current.calibration_zero_observation_sha256,
    )
    driver = live_transport._Driver(
        parent,
        nonce=NONCE,
        plan_sha256=plan.plan_sha256,
        version=live_transport._COLLECTOR_TYPED_VERSION,
        deadline=15.0,
        clock=lambda: 0.0,
    )

    result = live_transport._drive_typed_collector_driver(
        snapshot,
        _initial_stop(snapshot),
        driver,
        plan=plan,
        session_inputs=effective,
        expected_parent_identity=(PARENT_PID, PARENT_START),
        expected_tracee_identity=(
            snapshot.snapshot_pid,
            snapshot.snapshot_start_time_ticks,
        ),
    )

    assert result.trace_result.resume_count == 3
    assert result.parent_pid == PARENT_PID
    assert launcher_calls == [plan, plan]


def test_v5d8h_bad_post_stop_spends_ticket_and_aborts(
    bridge_plan,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan, _calls = bridge_plan
    snapshot = _typed_snapshot()
    parent = TypedParentTransport(snapshot, plan, corrupt_resume=0)
    poisoned: list[bool] = []
    original = typed_trace.TypedCollectorTraceSession.complete_stop

    def recording_complete(self, *args, **kwargs):
        try:
            return original(self, *args, **kwargs)
        except typed_trace.TypedCollectorTraceError:
            poisoned.append(self.poisoned)
            raise

    monkeypatch.setattr(
        typed_trace.TypedCollectorTraceSession,
        "complete_stop",
        recording_complete,
    )
    with pytest.raises(LiveTraceTransportError):
        _run(snapshot, parent, plan)

    assert poisoned == [True]
    assert parent.aborted is True
    assert parent.resume_count == 1


def test_v5d8h_rejects_legacy_snapshot_and_non_current_inputs(
    bridge_plan,
) -> None:
    plan, _calls = bridge_plan
    typed = _typed_snapshot()
    parent = TypedParentTransport(typed, plan)
    with pytest.raises(ValueError, match="schema-v2"):
        run_typed_collector_host_bridge(
            fixed_snapshot(),
            _initial_stop(typed),
            parent,
            nonce=NONCE,
            plan=plan,
            current_run_inputs=_current_run_inputs(),
            clock=lambda: 0.0,
        )
    with pytest.raises(ValueError, match="current-run"):
        run_typed_collector_host_bridge(
            typed,
            _initial_stop(typed),
            parent,
            nonce=NONCE,
            plan=plan,
            current_run_inputs=object(),
            clock=lambda: 0.0,
        )

    assert not parent.writes
    assert live_transport._COLLECTOR_ROOT_VERSION == "v5d8b"
    assert live_transport._COLLECTOR_CURRENT_RUN_ZERO_SESSION_VERSION == "v5d8g"
    assert live_transport._COLLECTOR_TYPED_VERSION == "v5d8h"


def test_v5d8h_attests_plan_and_current_launcher_before_io(
    held,
    launcher,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot = _typed_snapshot()
    inputs = _current_run_inputs()
    stale = phase1d5_plan(plan_for(held, launcher))
    parent = TypedParentTransport(snapshot, stale)
    monkeypatch.setattr(live_transport, "attest_launcher", lambda _plan: None)

    with pytest.raises(ValueError, match="launcher attestation"):
        _run(snapshot, parent, stale)
    assert not parent.writes

    forged = _retarget_launcher(stale, inputs.trace_all_launcher_sha256)
    object.__setattr__(forged, "target_entry_rip", forged.target_entry_rip + 1)
    with pytest.raises(ValueError, match="launcher attestation"):
        _run(snapshot, parent, forged)
    assert not parent.writes


@pytest.mark.parametrize(
    "changes",
    (
        {"parent_pid": 73},
        {"tracee_start_delta": 1},
        {"bound_ssp_available": False},
    ),
)
def test_v5d8h_rejects_bound_identity_or_shstk(
    bridge_plan,
    changes,
) -> None:
    plan, _calls = bridge_plan
    snapshot = _typed_snapshot()
    parent = TypedParentTransport(snapshot, plan, **changes)

    with pytest.raises(LiveTraceTransportError):
        _run(snapshot, parent, plan)

    assert parent.aborted is True
    assert parent.resume_count == 0


def test_v5d8h_rejects_initial_stop_without_shstk_before_io(bridge_plan) -> None:
    plan, _calls = bridge_plan
    snapshot = _typed_snapshot()
    parent = TypedParentTransport(snapshot, plan)
    stopped = typed_trace.TypedCollectorStopState(
        snapshot.snapshot_pid,
        ORDERED.root_entry_rip,
        0x9007,
        0,
        False,
    )

    with pytest.raises(ValueError, match="SHSTK"):
        run_typed_collector_host_bridge(
            snapshot,
            stopped,
            parent,
            nonce=NONCE,
            plan=plan,
            current_run_inputs=_current_run_inputs(),
            clock=lambda: 0.0,
        )
    assert not parent.writes


@pytest.mark.parametrize(
    "changes, expected_resumes",
    (
        ({"pre_ssp_unavailable_at": 0}, 0),
        ({"post_ssp_unavailable_at": 0}, 1),
        ({"tamper_request_at": 0}, 0),
        ({"repeat_capture_at": 1}, 1),
        ({"tamper_stop_capture_at": 0}, 1),
    ),
)
def test_v5d8h_rejects_capture_and_stop_splices(
    bridge_plan,
    changes,
    expected_resumes,
) -> None:
    plan, _calls = bridge_plan
    snapshot = _typed_snapshot()
    parent = TypedParentTransport(snapshot, plan, **changes)

    with pytest.raises(LiveTraceTransportError):
        _run(snapshot, parent, plan)

    assert parent.aborted is True
    assert parent.resume_count == expected_resumes


def test_v5d8h_requires_all_four_cleanup_truths(bridge_plan) -> None:
    plan, _calls = bridge_plan
    snapshot = _typed_snapshot()
    parent = TypedParentTransport(
        snapshot,
        plan,
        cleanup=("1", "0", "1", "1"),
    )

    with pytest.raises(LiveTraceTransportError, match="cleanup"):
        _run(snapshot, parent, plan)

    assert parent.resume_count == 3
    assert parent.aborted is True


def test_v5d8h_replays_before_finish_and_rejects_divergence(
    bridge_plan,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan, _calls = bridge_plan
    snapshot = _typed_snapshot()
    parent = TypedParentTransport(snapshot, plan)
    monkeypatch.setattr(
        live_transport,
        "_replay_typed_bridge_evidence",
        lambda *_args: ((), object()),
    )

    with pytest.raises(LiveTraceTransportError, match="replay result"):
        _run(snapshot, parent, plan)

    assert parent.resume_count == 3
    assert not any(
        kind == "TYPED_COLLECTOR_FINISH" for kind, _fields in parent.writes
    )
    assert parent.aborted is True


def test_v5d8h_resource_cap_is_derived_and_rejects_before_io(
    bridge_plan,
) -> None:
    plan, _calls = bridge_plan
    snapshot = _typed_snapshot()
    parent = TypedParentTransport(snapshot, plan)
    expected = min(
        (
            live_transport._MAX_FRAMES - live_transport._TYPED_FIXED_FRAMES
        ) // live_transport._TYPED_FRAMES_PER_STEP,
        (
            live_transport._MAX_WIRE_BYTES
            - live_transport._TYPED_FIXED_WIRE_BYTES
        ) // live_transport._TYPED_WIRE_BYTES_PER_STEP,
        (
            live_transport._MAX_MEMORY_BYTES
            - live_transport._TYPED_FIXED_MEMORY_BYTES
        ) // live_transport._TYPED_MEMORY_BYTES_PER_STEP,
        live_transport._MAX_TRACE_STEPS,
    )
    assert live_transport._MAX_TYPED_TRACE_STEPS == expected

    with pytest.raises(ValueError, match="step cap"):
        _run(
            snapshot,
            parent,
            plan,
            max_steps=live_transport._MAX_TYPED_TRACE_STEPS + 1,
        )
    assert not parent.writes


def test_v5d8h_integrated_prelude_consumption_reduces_capacity_before_io(
    bridge_plan,
) -> None:
    plan, _calls = bridge_plan
    snapshot = _typed_snapshot()

    def driver_with_capacity(parent, steps: int):
        driver = live_transport._Driver(
            parent,
            nonce=NONCE,
            plan_sha256=plan.plan_sha256,
            version=live_transport._COLLECTOR_TYPED_VERSION,
            deadline=15.0,
            clock=lambda: 0.0,
        )
        driver.frames = (
            live_transport._MAX_FRAMES
            - live_transport._TYPED_FIXED_FRAMES
            - steps * live_transport._TYPED_FRAMES_PER_STEP
        )
        driver.wire_bytes = (
            live_transport._MAX_WIRE_BYTES
            - live_transport._TYPED_FIXED_WIRE_BYTES
            - steps * live_transport._TYPED_WIRE_BYTES_PER_STEP
        )
        driver.memory_bytes = (
            live_transport._MAX_MEMORY_BYTES
            - live_transport._TYPED_FIXED_MEMORY_BYTES
            - steps * live_transport._TYPED_MEMORY_BYTES_PER_STEP
        )
        return driver

    accepted_parent = TypedParentTransport(snapshot, plan)
    accepted_driver = driver_with_capacity(accepted_parent, 3)
    assert live_transport._remaining_typed_step_capacity(accepted_driver) == 3
    result = live_transport._drive_typed_collector_driver(
        snapshot,
        _initial_stop(snapshot),
        accepted_driver,
        plan=plan,
        session_inputs=_current_run_inputs(),
        expected_parent_identity=None,
        expected_tracee_identity=(
            snapshot.snapshot_pid,
            snapshot.snapshot_start_time_ticks,
        ),
        max_steps=3,
    )
    assert result.trace_result.resume_count == 3

    rejected_parent = TypedParentTransport(snapshot, plan)
    rejected_driver = driver_with_capacity(rejected_parent, 3)
    with pytest.raises(ValueError, match="remaining transport capacity"):
        live_transport._drive_typed_collector_driver(
            snapshot,
            _initial_stop(snapshot),
            rejected_driver,
            plan=plan,
            session_inputs=_current_run_inputs(),
            expected_parent_identity=None,
            expected_tracee_identity=(
                snapshot.snapshot_pid,
                snapshot.snapshot_start_time_ticks,
            ),
            max_steps=4,
        )
    assert not rejected_parent.writes


def test_v5d8h_rejects_reachable_syscall_before_io(
    bridge_plan,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan, _calls = bridge_plan
    snapshot = _typed_snapshot()
    parent = TypedParentTransport(snapshot, plan)
    instructions, _effects, blocks, _programs = snapshot.typed_trace_components()
    dynamic = LIBC_BIAS + LIBC_START.virtual_address
    reachable = tuple(
        block._replace(terminator="syscall")
        if block.start_rip == dynamic else block
        for block in blocks
    )
    original = live_transport._preflight_typed_bridge

    def reject_graph(_blocks, _instructions, initial_rip, max_steps):
        return original(reachable, instructions, initial_rip, max_steps)

    monkeypatch.setattr(
        live_transport,
        "_preflight_typed_bridge",
        reject_graph,
    )
    with pytest.raises(ValueError, match="preflight"):
        _run(snapshot, parent, plan)
    assert not parent.writes


@pytest.mark.parametrize("typed_collector", (True, 1, "yes"))
def test_v5d8h_live_entrypoint_requires_exact_current_run_lane_before_io(
    bridge_plan,
    typed_collector,
) -> None:
    plan, _launcher_calls = bridge_plan
    snapshot = _typed_snapshot()
    parent = TypedParentTransport(snapshot, plan)

    with pytest.raises(ValueError, match="typed collector"):
        live_transport.run_live_trace_transport(
            plan,
            parent,
            nonce=NONCE,
            typed_collector=typed_collector,
        )

    assert not parent.writes


def test_v5d8h_bounds_preflight_graph_states_before_io(
    bridge_plan,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan, _calls = bridge_plan
    snapshot = _typed_snapshot()
    parent = TypedParentTransport(snapshot, plan)
    monkeypatch.setattr(live_transport, "_MAX_TYPED_PREFLIGHT_STATES", 2)

    with pytest.raises(ValueError, match="preflight"):
        _run(snapshot, parent, plan)
    assert not parent.writes
