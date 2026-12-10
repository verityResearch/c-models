"""Pure Phase-1D2 host-transport contract tests."""

from __future__ import annotations

from collections import deque
from dataclasses import fields, replace
import hashlib
import inspect
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import pytest

from src.verification import forward_edge_live_parent as live_parent
from src.verification import forward_edge_live_decoder as live_decoder
from src.verification import forward_edge_live_transport as live_transport
from src.verification import forward_edge_collector_session as collector_session
from src.verification import forward_edge_collector_trace as collector_trace
from src.verification import forward_edge_startup_syscall as startup_syscall
from src.verification import (
    forward_edge_missing_rip_pre_relocation_boundary as pre_relocation,
)
from src.verification import (
    forward_edge_asan_interceptor_writer_plan as asan_writer_plan,
)
from src.verification import forward_edge_runtime_block_index as runtime_block_index
from src.verification import forward_edge_ordered_startup as ordered_startup
from src.verification.forward_edge_live_parent import (
    RuntimeCredentials,
    RuntimeExecutable,
    RuntimeFd,
    RuntimeMap,
    RuntimeSnapshot,
    TraceStop,
)
from src.verification.forward_edge_live_decoder import bind_live_decoder_runtime
from src.verification.forward_edge_ordered_startup import (
    MainEntryAnchor,
    OrderedStartupTransition,
)
from src.verification.forward_edge_pre_root_syscall import (
    load_phase1d5_pre_root_syscall_policy,
)
from src.verification.forward_edge_trace_model import TraceBlock, TraceEntry
from src.verification.forward_edge_live_transport import (
    LiveTraceCleanupEvidence,
    LiveTraceTransportError,
    run_live_trace_transport,
)
from src.verification.forward_edge_asan_interceptor_write_protocol import (
    PRE_INSTRUCTION_REGISTER_NAMES,
)


def _write_stop_register_fields(rip: int) -> tuple[str, ...]:
    values = ["0"] * len(PRE_INSTRUCTION_REGISTER_NAMES)
    values[PRE_INSTRUCTION_REGISTER_NAMES.index("rip")] = f"{rip:x}"
    return tuple(values)
from src.verification.forward_edge_runtime_object_bijection import (
    RuntimeKernelExecPolicy,
    RuntimeObjectSeal,
)
from test_forward_edge_live_parent import (
    CALL_BYTES,
    CALL_DIGEST,
    RETURN,
    TARGET,
    TARGET_BYTES,
    WRAPPER,
    clean_snapshot,
    caller_entry_for,
    eager_environment_evidence,
    eager_phase1d4_plan,
    eager_phase1d5_plan,
    entry_for,
    held,
    launcher,
    phase1d4_snapshot_and_seal,
    phase1d5_plan,
    plan_for,
    root_return_stop,
)
from test_forward_edge_runtime_object_bijection import (
    VDSO_START,
    clean_evidence as clean_object_evidence,
)
from test_forward_edge_dynamic_plt_slot_trace import (
    INSTRUCTION as DYNAMIC_PLT_INSTRUCTION,
    _matching_inventory as dynamic_plt_matching_inventory,
)


def test_nonzero_terminal_transport_orders_post_filter_recheck(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakePlan:
        plan_sha256 = "a" * 64
        slot_count = 1
        mprotect_call_count = 1

        def __init__(self) -> None:
            slot = SimpleNamespace(runtime_address=0x4100, expected_value=0x5100)
            self.spans = (
                SimpleNamespace(
                    start=0x4000,
                    end=0x5000,
                    mapping_start=0x4000,
                    mapping_end=0x5000,
                ),
            )
            self.pages = (
                SimpleNamespace(start=0x4000, end=0x5000, slots=(slot,)),
            )

        def canonical_bytes(self) -> bytes:
            return b"ordinary-plan"

    class FakeBinding:
        binding_sha256 = "b" * 64
        _application_plan = object()

        def canonical_bytes(self) -> bytes:
            return b"runtime-binding"

    class FakeNonzeroPlan:
        plan_sha256 = "8" * 64
        slot_count = 8

        def __init__(self, ordinary: FakePlan) -> None:
            self._ordinary_plan = ordinary
            self.words = tuple(
                SimpleNamespace(
                    runtime_address=0x6000 + ordinal * 8,
                    expected_value=0x7000 + ordinal,
                    mapping_start=0x6000,
                    mapping_end=0x7000,
                    pre_permissions="r--p",
                )
                for ordinal in range(8)
            )

        def _fast_validate(self) -> bool:
            return True

        def _state_bytes(self) -> bytes:
            return b"nonzero-plan"

    class FakeGlobDatPlan:
        plan_sha256 = "6" * 64
        slot_count = 4

        def __init__(self, ordinary: FakePlan) -> None:
            self._ordinary_plan = ordinary
            self.words = tuple(
                SimpleNamespace(
                    runtime_address=0x6800 + ordinal * 8,
                    expected_value=0,
                    mapping_start=0x6000,
                    mapping_end=0x7000,
                    pre_permissions="r--p",
                )
                for ordinal in range(4)
            )

        def _fast_validate(self) -> bool:
            return True

        def _state_bytes(self) -> bytes:
            return b"glob-dat-plan"

    class FakeGlobDatObservation:
        def __init__(
            self,
            ordinal: int,
            runtime_address: int,
            expected_value: int,
            mapping_start: int,
            mapping_end: int,
            permissions: str,
            session_sha256: str,
            phase: str,
        ) -> None:
            self.ordinal = ordinal
            self.runtime_address = runtime_address
            self.expected_value = expected_value
            self.mapping_start = mapping_start
            self.mapping_end = mapping_end
            self.permissions = permissions
            self.session_sha256 = session_sha256
            self.phase = phase

        def canonical_payload(self) -> dict[str, object]:
            return {"phase": self.phase, "value": self.expected_value}

    class FakeStartupPlan:
        plan_sha256 = "5" * 64
        slot_count = 1

        def __init__(self, ordinary: FakePlan) -> None:
            self._ordinary_plan = ordinary
            self.words = (
                SimpleNamespace(
                    runtime_address=0x6900,
                    expected_value=0x7900,
                    mapping_start=0x6000,
                    mapping_end=0x8000,
                    pre_permissions="r--p",
                ),
            )

        def _fast_validate(self) -> bool:
            return True

        def _state_bytes(self) -> bytes:
            return b"startup-singleton-plan"

    class FakeStartupObservation(FakeGlobDatObservation):
        pass

    class FakeLazyPlan:
        plan_sha256 = "4" * 64
        slot_count = 10

        def __init__(self, ordinary: FakePlan) -> None:
            self._ordinary_plan = ordinary
            self.words = tuple(
                SimpleNamespace(
                    runtime_address=0x4200 + ordinal * 8,
                    expected_value=0x7200 + ordinal,
                    target=SimpleNamespace(
                        object_index=3,
                        object_relative_address=0x2200 + ordinal,
                    ),
                    mapping_start=0x4000,
                    mapping_end=0x5000,
                    pre_permissions="rw-p",
                    protection_start=0x4000,
                    protection_end=0x5000,
                )
                for ordinal in range(10)
            )

        def _fast_validate(self) -> bool:
            return True

        def _state_bytes(self) -> bytes:
            return b"lazy-jump-slot-plan"

    class FakeLazyObservation:
        def __init__(
            self,
            ordinal: int,
            runtime_address: int,
            observed_value: int,
            target: object,
            mapping_start: int,
            mapping_end: int,
            permissions: str,
            session_sha256: str,
            phase: str,
        ) -> None:
            self.ordinal = ordinal
            self.runtime_address = runtime_address
            self.observed_value = observed_value
            self.target = target
            self.mapping_start = mapping_start
            self.mapping_end = mapping_end
            self.permissions = permissions
            self.session_sha256 = session_sha256
            self.phase = phase

        def canonical_payload(self) -> list[object]:
            return [self.ordinal, self.phase, self.observed_value]

    class FakeKillProgram:
        instruction_runtime_address = 0x8000
        fprog_runtime_address = 0x8100

        def digest(self) -> str:
            return "9" * 64

    class FakeBridge:
        syscall_gadget = SimpleNamespace(runtime_address=0x8200)
        kill_all_program = FakeKillProgram()

        def canonical_bytes(self) -> bytes:
            return b"bridge"

    class FakeOrdinaryEvidence:
        def __init__(self, plan: FakePlan, session: str) -> None:
            self._plan = plan
            self.session_sha256 = session
            self.result_sha256 = "7" * 64

        def canonical_bytes(self) -> bytes:
            return b"ordinary-result"

    class ScriptedDriver:
        def __init__(self) -> None:
            self.writes: list[tuple[str, tuple[object, ...]]] = []
            self.reads: list[str] = []
            self.session = ""

        def write(
            self,
            command: str,
            *values: object,
            resume: bool = False,
        ) -> None:
            del resume
            self.writes.append((command, values))
            if command == "PLT_PROTECTION_BEGIN":
                self.session = values[1]  # type: ignore[assignment]

        def read(self, command: str, count: int) -> tuple[str, ...]:
            self.reads.append(command)
            plan = "a" * 64
            nonzero = "8" * 64
            responses = {
                "PLT_PROTECTION_BEGUN": (
                    plan, self.session, "b", "c", "d", "e", "1",
                ),
                "NONZERO_MONITOR_BEGUN": (
                    plan, self.session, nonzero, "8",
                ),
                "NONZERO_MONITOR_FINISHED": (
                    plan, self.session, nonzero, "8",
                ),
                "NONZERO_MONITOR_POST_FILTERED": (
                    plan, self.session, nonzero, "8",
                ),
                "GLOB_DAT_TERMINAL_MONITOR_BEGUN": (
                    plan, self.session, "6" * 64, "4",
                ),
                "GLOB_DAT_TERMINAL_MONITOR_FINISHED": (
                    plan, self.session, "6" * 64, "4",
                ),
                "GLOB_DAT_TERMINAL_MONITOR_POST_FILTERED": (
                    plan, self.session, "6" * 64, "4",
                ),
                "STARTUP_SINGLETON_MONITOR_BEGUN": (
                    plan, self.session, "5" * 64, "1",
                ),
                "STARTUP_SINGLETON_MONITOR_FINISHED": (
                    plan, self.session, "5" * 64, "1",
                ),
                "STARTUP_SINGLETON_MONITOR_POST_FILTERED": (
                    plan, self.session, "5" * 64, "1",
                ),
                "LAZY_JUMP_SLOT_MONITOR_BEGUN": (
                    plan, self.session, "4" * 64, "a",
                ),
                "LAZY_JUMP_SLOT_MONITOR_FINISHED": (
                    plan, self.session, "4" * 64, "a",
                ),
                "LAZY_JUMP_SLOT_MONITOR_POST_FILTERED": (
                    plan, self.session, "4" * 64, "a",
                ),
                "PLT_PROTECTION_SLOT_OK": (
                    plan, self.session, "0", "4100", "5100",
                ),
                "PLT_PROTECTION_SPAN_OK": (
                    plan, self.session, "0", "0", "4000", "5000", "1",
                ),
                "PLT_PROTECTION_FINISHED": (
                    plan, self.session, "b", "c", "d", "e", "1",
                    "2", "1", "1", "9" * 64,
                ),
            }
            if command == "NONZERO_MONITOR_SLOT_OK":
                values = self.writes[-1][1]
                response = tuple(str(value) for value in values[:6])
            elif command == "GLOB_DAT_TERMINAL_MONITOR_SLOT_OK":
                values = self.writes[-1][1]
                response = tuple(str(value) for value in values[:8])
            elif command == "STARTUP_SINGLETON_MONITOR_SLOT_OK":
                values = self.writes[-1][1]
                response = tuple(str(value) for value in values[:8])
            elif command == "LAZY_JUMP_SLOT_MONITOR_SLOT_OK":
                values = self.writes[-1][1]
                response = tuple(str(value) for value in values[:8])
            else:
                response = responses[command]
            assert len(response) == count
            return response

    plan = FakePlan()
    binding = FakeBinding()
    monitor = FakeNonzeroPlan(plan)
    root = live_transport.LiveDecoderRootAnchor(
        11, 12, 13, 14, 0, 15, "e" * 64, "f" * 64
    )
    driver = ScriptedDriver()
    monkeypatch.setattr(
        live_transport._ordinary_plt_protection_module,
        "OrdinaryPltSlotProtectionPlan",
        FakePlan,
    )
    monkeypatch.setattr(
        live_transport._confined_application_module,
        "ConfinementApplicationRuntimeBinding",
        FakeBinding,
    )
    monkeypatch.setattr(
        live_transport._nonzero_terminal_module,
        "NonzeroAddendTerminalMonitorPlan",
        FakeNonzeroPlan,
    )
    monkeypatch.setattr(
        live_transport._glob_dat_terminal_module,
        "GlobDatTerminalMonitorPlan",
        FakeGlobDatPlan,
    )
    monkeypatch.setattr(
        live_transport._glob_dat_terminal_module,
        "GlobDatTerminalObservation",
        FakeGlobDatObservation,
    )
    monkeypatch.setattr(
        live_transport._startup_singleton_module,
        "StartupSingletonMonitorPlan",
        FakeStartupPlan,
        raising=False,
    )
    monkeypatch.setattr(
        live_transport._startup_singleton_module,
        "StartupSingletonObservation",
        FakeStartupObservation,
        raising=False,
    )
    monkeypatch.setattr(
        live_transport._lazy_jump_slot_module,
        "LazyJumpSlotLiveMonitorPlan",
        FakeLazyPlan,
    )
    monkeypatch.setattr(
        live_transport._lazy_jump_slot_terminal_module,
        "LazyJumpSlotTerminalObservation",
        FakeLazyObservation,
    )
    monkeypatch.setattr(
        live_transport._confined_application_module,
        "make_confinement_i4d0_bridge",
        lambda *_args: FakeBridge(),
    )
    monkeypatch.setattr(
        live_transport._ordinary_plt_immutability_module,
        "bind_ordinary_plt_slot_immutability",
        lambda observed_plan, _runtime, **kwargs: FakeOrdinaryEvidence(
            observed_plan, kwargs["session_sha256"]
        ),
    )

    (
        ordinary,
        resolver,
        pre,
        post,
        glob_pre,
        glob_post,
        startup_pre,
        startup_post,
        lazy_pre,
        lazy_post,
        loader_proof,
        terminal_zero_proof,
    ) = (
        live_transport._drive_ordinary_plt_slot_protection(
            driver,  # type: ignore[arg-type]
            plan,
            binding,
            None,
            monitor,
            None,
            None,
            root_anchor=root,
            decoder_seal=SimpleNamespace(seal_sha256="c" * 64),
            nonce="d" * 32,
        )
    )

    assert ordinary._plan is plan
    assert resolver is None
    assert glob_pre is glob_post is None
    assert startup_pre is startup_post is None
    assert lazy_pre is lazy_post is None
    assert loader_proof is None
    assert terminal_zero_proof is None
    assert len(pre) == len(post) == 8
    assert {row.phase for row in pre} == {"pre"}
    assert {row.phase for row in post} == {"post_kill_all"}
    assert driver.reads[-2:] == [
        "NONZERO_MONITOR_POST_FILTERED",
        "PLT_PROTECTION_FINISHED",
    ]
    commands = [command for command, _values in driver.writes]
    assert commands.count("NONZERO_MONITOR_SLOT") == 8
    assert commands.count("PLT_PROTECTION_SPAN") == 1
    assert commands.index("NONZERO_MONITOR_FINISH") < commands.index(
        "PLT_PROTECTION_SPAN"
    )

    glob_driver = ScriptedDriver()
    glob_monitor = FakeGlobDatPlan(plan)
    (
        ordinary,
        resolver,
        nonzero_pre,
        nonzero_post,
        glob_pre,
        glob_post,
        startup_pre,
        startup_post,
        lazy_pre,
        lazy_post,
        loader_proof,
        terminal_zero_proof,
    ) = (
        live_transport._drive_ordinary_plt_slot_protection(
            glob_driver,  # type: ignore[arg-type]
            plan,
            binding,
            None,
            None,
            glob_monitor,
            None,
            root_anchor=root,
            decoder_seal=SimpleNamespace(seal_sha256="c" * 64),
            nonce="d" * 32,
        )
    )
    assert ordinary._plan is plan
    assert resolver is None
    assert nonzero_pre is nonzero_post is None
    assert startup_pre is startup_post is None
    assert lazy_pre is lazy_post is None
    assert loader_proof is None
    assert terminal_zero_proof is None
    assert len(glob_pre) == len(glob_post) == 4
    assert {row.expected_value for row in (*glob_pre, *glob_post)} == {0}
    assert {row.phase for row in glob_pre} == {"pre"}
    assert {row.phase for row in glob_post} == {"post_kill_all"}
    assert glob_driver.reads[-2:] == [
        "GLOB_DAT_TERMINAL_MONITOR_POST_FILTERED",
        "PLT_PROTECTION_FINISHED",
    ]
    glob_commands = [command for command, _values in glob_driver.writes]
    assert glob_commands.count("GLOB_DAT_TERMINAL_MONITOR_SLOT") == 4
    glob_slot_writes = [
        values for command, values in glob_driver.writes
        if command == "GLOB_DAT_TERMINAL_MONITOR_SLOT"
    ]
    assert all(len(values) == 9 for values in glob_slot_writes)
    assert {(values[6], values[7], values[8]) for values in glob_slot_writes} == {
        ("6000", "7000", "r--p")
    }
    assert glob_commands.index("GLOB_DAT_TERMINAL_MONITOR_FINISH") < (
        glob_commands.index("PLT_PROTECTION_SPAN")
    )

    startup_driver = ScriptedDriver()
    startup_monitor = FakeStartupPlan(plan)
    (
        ordinary,
        resolver,
        nonzero_pre,
        nonzero_post,
        glob_pre,
        glob_post,
        startup_pre,
        startup_post,
        lazy_pre,
        lazy_post,
        loader_proof,
        terminal_zero_proof,
    ) = live_transport._drive_ordinary_plt_slot_protection(
        startup_driver,  # type: ignore[arg-type]
        plan,
        binding,
        None,
        None,
        None,
        startup_monitor,
        root_anchor=root,
        decoder_seal=SimpleNamespace(seal_sha256="c" * 64),
        nonce="d" * 32,
    )
    assert ordinary._plan is plan
    assert resolver is None
    assert nonzero_pre is nonzero_post is None
    assert glob_pre is glob_post is None
    assert lazy_pre is lazy_post is None
    assert loader_proof is None
    assert terminal_zero_proof is None
    assert len(startup_pre) == len(startup_post) == 1
    assert {row.expected_value for row in (*startup_pre, *startup_post)} == {
        0x7900
    }
    assert {row.phase for row in startup_pre} == {"pre"}
    assert {row.phase for row in startup_post} == {"post_kill_all"}
    assert startup_driver.reads[-2:] == [
        "STARTUP_SINGLETON_MONITOR_POST_FILTERED",
        "PLT_PROTECTION_FINISHED",
    ]
    startup_commands = [
        command for command, _values in startup_driver.writes
    ]
    assert startup_commands.count("STARTUP_SINGLETON_MONITOR_SLOT") == 1
    startup_slot = next(
        values
        for command, values in startup_driver.writes
        if command == "STARTUP_SINGLETON_MONITOR_SLOT"
    )
    assert startup_slot[5] == "7900"
    assert startup_commands.index("STARTUP_SINGLETON_MONITOR_FINISH") < (
        startup_commands.index("PLT_PROTECTION_SPAN")
    )

    lazy_driver = ScriptedDriver()
    lazy_monitor = FakeLazyPlan(plan)
    (
        ordinary,
        resolver,
        nonzero_pre,
        nonzero_post,
        glob_pre,
        glob_post,
        startup_pre,
        startup_post,
        lazy_pre,
        lazy_post,
        loader_proof,
        terminal_zero_proof,
    ) = live_transport._drive_ordinary_plt_slot_protection(
        lazy_driver,  # type: ignore[arg-type]
        plan,
        binding,
        None,
        None,
        None,
        startup_monitor,
        lazy_monitor,
        root_anchor=root,
        decoder_seal=SimpleNamespace(seal_sha256="c" * 64),
        nonce="d" * 32,
    )
    assert ordinary._plan is plan
    assert resolver is None
    assert nonzero_pre is nonzero_post is None
    assert glob_pre is glob_post is None
    assert len(startup_pre) == len(startup_post) == 1
    assert len(lazy_pre) == len(lazy_post) == 10
    assert loader_proof is None
    assert terminal_zero_proof is None
    assert {row.permissions for row in lazy_pre} == {"rw-p"}
    assert {row.permissions for row in lazy_post} == {"r--p"}
    assert tuple(row.observed_value for row in lazy_pre) == tuple(
        row.observed_value for row in lazy_post
    )
    assert lazy_driver.session != startup_driver.session
    assert lazy_driver.reads[-3:] == [
        "LAZY_JUMP_SLOT_MONITOR_POST_FILTERED",
        "STARTUP_SINGLETON_MONITOR_POST_FILTERED",
        "PLT_PROTECTION_FINISHED",
    ]
    lazy_commands = [command for command, _values in lazy_driver.writes]
    assert lazy_commands.count("LAZY_JUMP_SLOT_MONITOR_SLOT") == 10
    assert lazy_commands.index("STARTUP_SINGLETON_MONITOR_FINISH") < (
        lazy_commands.index("PLT_PROTECTION_SPAN")
    )
    assert lazy_commands.index("PLT_PROTECTION_SPAN") < (
        lazy_commands.index("LAZY_JUMP_SLOT_MONITOR_FINISH")
    )

    class FakeLoaderRootObservation:
        phase = "root"

        def __init__(self) -> None:
            self.words = tuple(
                SimpleNamespace(
                    runtime_address=0x6A00 + ordinal * 8,
                    runtime_value=0x8A00 + ordinal,
                    map_start=0x6000,
                    map_end=0x8000,
                    map_permissions="r--p",
                )
                for ordinal in range(5)
            )

        def canonical_bytes(self) -> bytes:
            return b"loader-root"

    class LoaderDriver(ScriptedDriver):
        def read(self, command: str, count: int) -> tuple[str, ...]:
            if command in {
                "STARTUP_SINGLETON_MONITOR_BEGUN",
                "STARTUP_SINGLETON_MONITOR_FINISHED",
                "STARTUP_SINGLETON_MONITOR_POST_FILTERED",
            }:
                self.reads.append(command)
                return ("a" * 64, self.session, "5" * 64, "6")
            return super().read(command, count)

    loader_root = FakeLoaderRootObservation()
    proof = object()
    proof_mints: list[tuple[object, str, int, tuple[str, ...]]] = []

    def mint_proof(
        observed: object,
        *,
        session_sha256: str,
        combined_monitor_word_count: int,
    ) -> object:
        proof_mints.append(
            (
                observed,
                session_sha256,
                combined_monitor_word_count,
                tuple(loader_driver.reads),
            )
        )
        return SimpleNamespace(canonical_bytes=lambda: b"proof")

    monkeypatch.setattr(
        live_transport._loader_relro_hook_module,
        "LoaderRelroHookRootObservation",
        FakeLoaderRootObservation,
    )
    monkeypatch.setattr(
        live_transport._loader_relro_hook_module,
        "_mint_loader_relro_hook_post_filter_proof",
        mint_proof,
    )
    loader_driver = LoaderDriver()
    loader_result = live_transport._drive_ordinary_plt_slot_protection(
        loader_driver,  # type: ignore[arg-type]
        plan,
        binding,
        None,
        None,
        None,
        startup_monitor,
        lazy_monitor,
        loader_root,
        root_anchor=root,
        decoder_seal=SimpleNamespace(seal_sha256="c" * 64),
        nonce="d" * 32,
    )
    assert loader_result[-2] is not None
    assert loader_result[-1] is None
    loader_commands = [
        command for command, _values in loader_driver.writes
    ]
    assert loader_commands.count("STARTUP_SINGLETON_MONITOR_SLOT") == 6
    assert loader_commands.index(
        "STARTUP_SINGLETON_MONITOR_FINISH"
    ) < loader_commands.index("PLT_PROTECTION_FINISH")
    assert proof_mints == [
        (
            loader_root,
            loader_driver.session,
            6,
            tuple(loader_driver.reads),
        )
    ]
    assert "STARTUP_SINGLETON_MONITOR_POST_FILTERED" in proof_mints[0][3]
    assert proof_mints[0][3].index(
        "STARTUP_SINGLETON_MONITOR_POST_FILTERED"
    ) < proof_mints[0][3].index("PLT_PROTECTION_FINISHED")

    class FakeTerminalZeroRootObservation:
        phase = "root"

        def __init__(self) -> None:
            self.words = tuple(
                SimpleNamespace(
                    runtime_address=0x7A00 + ordinal * 8,
                    runtime_value=0,
                    map_start=0x7000,
                    map_end=0x8000,
                    map_permissions="rw-p",
                )
                for ordinal in range(3)
            )

        def canonical_bytes(self) -> bytes:
            return b"terminal-zero-root"

    class TerminalZeroDriver(LoaderDriver):
        def read(self, command: str, count: int) -> tuple[str, ...]:
            if command in {
                "STARTUP_SINGLETON_MONITOR_BEGUN",
                "STARTUP_SINGLETON_MONITOR_FINISHED",
                "STARTUP_SINGLETON_MONITOR_POST_FILTERED",
            }:
                self.reads.append(command)
                return ("a" * 64, self.session, "5" * 64, "9")
            return super().read(command, count)

    zero_root = FakeTerminalZeroRootObservation()
    zero_proof = object()
    zero_mints: list[tuple[object, str, int]] = []

    def mint_zero_proof(
        observed: object,
        *,
        session_sha256: str,
        combined_monitor_word_count: int,
    ) -> object:
        zero_mints.append(
            (observed, session_sha256, combined_monitor_word_count)
        )
        return SimpleNamespace(canonical_bytes=lambda: b"zero-proof")

    monkeypatch.setattr(
        live_transport._terminal_zero_callback_module,
        "RelocationAbsentTerminalZeroRootObservation",
        FakeTerminalZeroRootObservation,
    )
    monkeypatch.setattr(
        live_transport._terminal_zero_callback_module,
        "_mint_relocation_absent_terminal_zero_post_filter_proof",
        mint_zero_proof,
    )
    zero_driver = TerminalZeroDriver()
    zero_result = live_transport._drive_ordinary_plt_slot_protection(
        zero_driver,  # type: ignore[arg-type]
        plan,
        binding,
        None,
        None,
        None,
        startup_monitor,
        lazy_monitor,
        loader_root,
        zero_root,
        root_anchor=root,
        decoder_seal=SimpleNamespace(seal_sha256="c" * 64),
        nonce="d" * 32,
    )
    assert zero_result[-2] is not None
    assert zero_result[-1] is not None
    zero_commands = [
        command for command, _values in zero_driver.writes
    ]
    assert zero_commands.count("STARTUP_SINGLETON_MONITOR_SLOT") == 9
    zero_slot_values = [
        values[5]
        for command, values in zero_driver.writes
        if command == "STARTUP_SINGLETON_MONITOR_SLOT"
    ]
    assert zero_slot_values[:6] == [
        "7900",
        "8a00",
        "8a01",
        "8a02",
        "8a03",
        "8a04",
    ]
    assert zero_slot_values[6:] == ["0", "0", "0"]
    assert zero_mints == [(zero_root, zero_driver.session, 9)]

    class BadLazyDriver(ScriptedDriver):
        def read(self, command: str, count: int) -> tuple[str, ...]:
            response = super().read(command, count)
            if command == "LAZY_JUMP_SLOT_MONITOR_SLOT_OK":
                return (*response[:3], "99", *response[4:])
            return response

    with pytest.raises(
        live_transport.LiveTraceTransportError,
        match="pre-revalidation differs",
    ):
        live_transport._drive_ordinary_plt_slot_protection(
            BadLazyDriver(),  # type: ignore[arg-type]
            plan,
            binding,
            None,
            None,
            None,
            startup_monitor,
            lazy_monitor,
            root_anchor=root,
            decoder_seal=SimpleNamespace(seal_sha256="c" * 64),
            nonce="d" * 32,
        )
from test_forward_edge_live_decoder import (
    CLOSED_LIBC_BYTES as DECODER_CLOSED_LIBC_BYTES,
    CLOSED_ROOT_BYTES as DECODER_CLOSED_ROOT_BYTES,
    LIBC_BYTES as DECODER_LIBC_BYTES,
    ROOT_BYTES as DECODER_ROOT_BYTES,
    complete_policy as complete_decoder_policy_fixture,
    policy as decoder_policy_fixture,
    runtime_evidence as decoder_runtime_evidence,
)
from test_forward_edge_collector_session import (
    LIBC_BIAS as COLLECTOR_LIBC_BIAS,
    LIBC_START as COLLECTOR_LIBC_START,
    LIBC_SYSCALL as COLLECTOR_LIBC_SYSCALL,
    LIBC_SYSCALL_NEXT as COLLECTOR_LIBC_SYSCALL_NEXT,
    ORDERED as COLLECTOR_ORDERED,
    runtime_index as collector_runtime_index_fixture,
    snapshot as collector_snapshot_fixture,
)


NONCE = "0123456789abcdef0123456789abcdef"
ABORT_REASON_HEX = "70726f746f636f6c5f6572726f72"


def _pin_collected_live_decoder_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep dynamic exact-type imports aligned after pipeline tests evict src.*."""
    monkeypatch.setitem(sys.modules, live_decoder.__name__, live_decoder)
    verification_package = sys.modules.get("src.verification")
    if verification_package is None:  # pragma: no cover - collection invariant
        raise AssertionError("src.verification is not loaded")
    monkeypatch.setattr(
        verification_package,
        "forward_edge_live_decoder",
        live_decoder,
        raising=False,
    )


def _pin_collected_collector_modules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep D8/D8A exact-type imports aligned after src.* eviction tests."""
    verification_package = sys.modules.get("src.verification")
    if verification_package is None:  # pragma: no cover - collection invariant
        raise AssertionError("src.verification is not loaded")
    for module, attribute in (
        (collector_session, "forward_edge_collector_session"),
        (collector_trace, "forward_edge_collector_trace"),
        (startup_syscall, "forward_edge_startup_syscall"),
        (runtime_block_index, "forward_edge_runtime_block_index"),
        (ordered_startup, "forward_edge_ordered_startup"),
    ):
        monkeypatch.setitem(sys.modules, module.__name__, module)
        monkeypatch.setattr(
            verification_package,
            attribute,
            module,
            raising=False,
        )


def test_decoder_module_pin_restores_evicted_package_attribute(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    verification_package = sys.modules["src.verification"]
    monkeypatch.delattr(
        verification_package,
        "forward_edge_live_decoder",
        raising=False,
    )

    _pin_collected_live_decoder_module(monkeypatch)

    assert sys.modules[live_decoder.__name__] is live_decoder
    assert verification_package.forward_edge_live_decoder is live_decoder


def _uint(value: int) -> str:
    return f"{value:x}"


def _text(value: str) -> str:
    return value.encode("utf-8").hex()


def _frame(plan, sequence: int, kind: str, *fields: str) -> bytes:
    version = (
        "v5c1"
        if plan.ordered_startup_policy is not None
        else (
            "v4e1"
            if live_parent._live_object_policy_is_eager(
                plan.live_object_policy
            )
            else "v4c1"
            if plan.live_object_policy is not None
            else "v3c1"
        )
    )
    return (
        "\t".join(
            (kind, version, NONCE, plan.plan_sha256, f"{sequence:016x}", *fields)
        )
        + "\n"
    ).encode("ascii")


class Transcript:
    def __init__(self, plan) -> None:
        self.plan = plan
        self.sequence = 0
        self.incoming: list[bytes] = []
        self.writes: list[bytes] = []

    def receive(self, kind: str, *fields: str) -> bytes:
        line = _frame(self.plan, self.sequence, kind, *fields)
        self.incoming.append(line)
        self.sequence += 1
        return line

    def send(self, kind: str, *fields: str) -> bytes:
        line = _frame(self.plan, self.sequence, kind, *fields)
        self.writes.append(line)
        self.sequence += 1
        return line


class ScriptedTransport:
    def __init__(
        self,
        incoming: list[bytes],
        *,
        expected_writes: list[bytes] | None = None,
        read_error_at: int | None = None,
        write_error_kind: bytes | None = None,
    ) -> None:
        self.incoming = deque(incoming)
        self.expected_writes = (
            None if expected_writes is None else deque(expected_writes)
        )
        self.read_error_at = read_error_at
        self.write_error_kind = write_error_kind
        self.reads = 0
        self.writes: list[bytes] = []

    def read_line(self, deadline: float) -> bytes:
        assert deadline > 0
        self.reads += 1
        if self.read_error_at == self.reads:
            raise OSError("injected read failure")
        if not self.incoming:
            raise EOFError("scripted transport exhausted")
        return self.incoming.popleft()

    def write(self, payload: bytes, deadline: float) -> None:
        assert deadline > 0
        self.writes.append(payload)
        if self.write_error_kind is not None and payload.startswith(
            self.write_error_kind + b"\t"
        ):
            self.write_error_kind = None
            raise OSError("injected write failure")
        if self.expected_writes is not None:
            assert self.expected_writes
            assert payload == self.expected_writes.popleft()


def _pre_relocation_wire_fixture():
    plan = object.__new__(pre_relocation.MissingRipPreRelocationBoundaryPlan)
    anchors = tuple(
        pre_relocation.ObjectLoadBiasAnchor(
            index, 0x1000, 0x401000 if index == 0 else 0x1000, 0x2000, "r-xp"
        )
        for index in range(5)
    )
    selectors = tuple(
        pre_relocation.PreRelocationSlotSelector(
            3 if ordinal < 32 else 4,
            0x2000 + ordinal * 8,
            0x8000 + ordinal * 8,
            3,
            0x10000 + min(ordinal, 30) * 16,
            3 if ordinal < 32 else 0,
            0x50000 + ordinal * 16,
            (
                "observe_irelative_resolver_return_and_slot_write"
                if ordinal < 32
                else "bind_ifunc_interposition_selection_and_slot_write"
            ),
            None if ordinal < 32 else ("strlen" if ordinal == 32 else "memcpy"),
            None if ordinal < 32 else "GLIBC_2.2.5",
        )
        for ordinal in range(34)
    )
    source = SimpleNamespace(
        rows=tuple(
            SimpleNamespace(method=selector.method)
            for selector in selectors
        ),
        irelative_count=32,
        interposition_count=2,
        unique_irelative_resolver_count=31,
    )
    for name, value in {
        "plan_sha256": "8" * 64,
        "causality_plan_sha256": "9" * 64,
        "object_count": 5,
        "slot_count": 34,
        "software_patch_count": 32,
        "load_bias_anchors": anchors,
        "selectors": selectors,
        "_source": source,
    }.items():
        object.__setattr__(plan, name, value)
    biases = (0, 0x700000000000, 0x710000000000, 0x720000000000, 0x730000000000)
    frames: list[tuple[str, tuple[str, ...]]] = [(
        "PRE_RELOC_BEGIN",
        (
            plan.plan_sha256,
            plan.causality_plan_sha256,
            _uint(41),
            _uint(biases[1] + 0xF240),
            _uint(0x7FFF0000),
            _uint(128),
            _uint(5),
            _uint(34),
            _uint(32),
        ),
    )]
    frames.extend(
        (
            "PRE_RELOC_BIAS",
            (
                _uint(anchor.object_index),
                _uint(biases[anchor.object_index]),
                _uint(anchor.file_offset),
                _uint(anchor.virtual_address),
                _uint(anchor.span_size),
            ),
        )
        for anchor in anchors
    )
    frames.extend(
        (
            "PRE_RELOC_SLOT",
            (
                _uint(ordinal),
                _uint(selector.site_object_index),
                _uint(selector.site_virtual_address),
                _uint(selector.slot_virtual_address),
                _uint(biases[selector.site_object_index] + selector.slot_virtual_address),
                _uint(0),
                _uint(biases[selector.target_object_index] + selector.target_virtual_address),
                "rw-p",
            ),
        )
        for ordinal, selector in enumerate(selectors)
    )
    patch_specs = {(0, 0x401000, 0)}
    patch_specs.update(
        (selector.resolver_object_index, selector.resolver_virtual_address, 1)
        for selector in selectors
        if selector.method.startswith("observe_irelative")
    )
    frames.extend(
        (
            "PRE_RELOC_PATCH",
            (
                _uint(ordinal),
                _uint(object_index),
                _uint(virtual_address),
                _uint(biases[object_index] + virtual_address),
                _uint((biases[object_index] + virtual_address) & ~7),
                _uint(0xF3),
                _uint(role),
            ),
        )
        for ordinal, (object_index, virtual_address, role) in enumerate(
            sorted(patch_specs)
        )
    )
    frames.append(("PRE_RELOC_END", (_uint(5), _uint(34), _uint(32))))
    incoming = [
        (
            "\t".join((
                kind,
                "v5d9e",
                NONCE,
                "a" * 64,
                f"{sequence:016x}",
                *fields,
            )) + "\n"
        ).encode("ascii")
        for sequence, (kind, fields) in enumerate(frames)
    ]
    return plan, incoming


def test_pre_relocation_boundary_wire_parser_binds_exact_order_and_counts() -> None:
    plan, incoming = _pre_relocation_wire_fixture()
    driver = live_transport._Driver(
        ScriptedTransport(incoming),
        nonce=NONCE,
        plan_sha256="a" * 64,
        version="v5d9e",
        deadline=time.monotonic() + 5.0,
        clock=time.monotonic,
    )

    result = live_transport._parse_pre_relocation_boundary(
        driver, plan=plan, expected_pid=41
    )

    assert result.tracee_pid == 41
    assert result.trap_code == 128
    assert len(result.load_biases) == 5
    assert len(result.slots) == 34
    assert len(result.patches) == 32


def test_pre_relocation_boundary_wire_parser_rejects_terminal_count_splice() -> None:
    plan, incoming = _pre_relocation_wire_fixture()
    incoming[-1] = incoming[-1].replace(b"\t20\n", b"\t1f\n")
    driver = live_transport._Driver(
        ScriptedTransport(incoming),
        nonce=NONCE,
        plan_sha256="a" * 64,
        version="v5d9e",
        deadline=time.monotonic() + 5.0,
        clock=time.monotonic,
    )
    with pytest.raises(LiveTraceTransportError, match="terminal counts differ"):
        live_transport._parse_pre_relocation_boundary(
            driver, plan=plan, expected_pid=41
        )


def _resolver_causality_wire_fixture():
    plan, _incoming = _pre_relocation_wire_fixture()
    frames: list[tuple[str, tuple[str, ...]]] = [(
        "CAUSALITY_BEGIN",
        (
            plan.causality_plan_sha256,
            plan.plan_sha256,
            _uint(41),
            _uint(0x401000),
            _uint(0x7FFF8000),
            _uint(0x7FFE8000),
            _uint(128),
            _uint(32),
            _uint(32),
            _uint(34),
        ),
    )]
    for ordinal in range(34):
        if ordinal < 32:
            entry_rsp = 0x7FFF0000 + ordinal * 0x20
            frames.append((
                "CAUSALITY_IREL",
                (
                    _uint(ordinal),
                    _uint(0x72010000 + min(ordinal, 30) * 16),
                    _uint(entry_rsp),
                    _uint(0x71002000),
                    _uint(entry_rsp + 8),
                    _uint(0x72050000 + ordinal * 16),
                    _uint(3),
                    _uint(0x72008000 + ordinal * 8),
                    _uint(0x71003000),
                    _uint(0x72050000 + ordinal * 16),
                    _uint(2 + (ordinal & 1)),
                    _uint(128),
                    _uint(2),
                    _uint(4),
                ),
            ))
        else:
            frames.append((
                "CAUSALITY_IFUNC",
                (
                    _uint(ordinal),
                    "strlen" if ordinal == 32 else "memcpy",
                    "GLIBC_2.2.5" if ordinal == 32 else "GLIBC_2.14",
                    _uint(0x73008000 + ordinal * 8),
                    _uint(0x71003000),
                    _uint(0x500000 + ordinal * 16),
                    _uint(ordinal - 32),
                    _uint(4),
                ),
            ))
    frames.append((
        "CAUSALITY_END",
        (_uint(32), _uint(2), _uint(32), _uint(32), _uint(34)),
    ))
    incoming = [
        (
            "\t".join((
                kind,
                "v5d9f",
                NONCE,
                "a" * 64,
                f"{sequence:016x}",
                *fields,
            )) + "\n"
        ).encode("ascii")
        for sequence, (kind, fields) in enumerate(frames)
    ]
    return plan, incoming


def test_resolver_causality_wire_parser_binds_exact_order_and_counts() -> None:
    plan, incoming = _resolver_causality_wire_fixture()
    driver = live_transport._Driver(
        ScriptedTransport(incoming),
        nonce=NONCE,
        plan_sha256="a" * 64,
        version="v5d9f",
        deadline=time.monotonic() + 5.0,
        clock=time.monotonic,
    )

    result = live_transport._parse_resolver_causality_trace(
        driver, plan=plan, expected_pid=41
    )

    assert result.tracee_pid == 41
    assert result.resolver_entry_count == 32
    assert len(result.irelative) == 32
    assert len(result.interposition) == 2


def test_resolver_causality_wire_parser_rejects_row_order_splice() -> None:
    plan, incoming = _resolver_causality_wire_fixture()
    fields = incoming[1].decode("ascii").rstrip("\n").split("\t")
    fields[5] = _uint(1)
    incoming[1] = ("\t".join(fields) + "\n").encode("ascii")
    driver = live_transport._Driver(
        ScriptedTransport(incoming),
        nonce=NONCE,
        plan_sha256="a" * 64,
        version="v5d9f",
        deadline=time.monotonic() + 5.0,
        clock=time.monotonic,
    )
    with pytest.raises(LiveTraceTransportError, match="order differs"):
        live_transport._parse_resolver_causality_trace(
            driver, plan=plan, expected_pid=41
        )


def test_resolver_causality_parser_services_interleaved_write_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan, original = _resolver_causality_wire_fixture()
    incoming = [
        (
            "\t".join((
                "WRITE_BLOCK_STOP",
                "v5d9r",
                NONCE,
                "a" * 64,
                "0000000000000000",
                f"{41:x}",
                "401000",
                "0",
                "400000",
                *_write_stop_register_fields(0x401000),
            )) + "\n"
        ).encode("ascii")
    ]
    for sequence, frame in enumerate(original, start=2):
        fields = frame.decode("ascii").rstrip("\n").split("\t")
        fields[1] = "v5d9r"
        fields[4] = f"{sequence:016x}"
        incoming.append(("\t".join(fields) + "\n").encode("ascii"))
    transport = ScriptedTransport(incoming)
    driver = live_transport._Driver(
        transport,
        nonce=NONCE,
        plan_sha256="a" * 64,
        version="v5d9r",
        deadline=time.monotonic() + 5.0,
        clock=time.monotonic,
    )
    stops: list[tuple[str, ...]] = []
    terminal: list[int] = []
    consumed: list[object] = []

    class Evidence:
        def canonical_bytes(self) -> bytes:
            return b"exact-write-transcript"

    class Session:
        def finish_observed_stop(self, *, stopped_rip: int) -> Evidence:
            terminal.append(stopped_rip)
            return Evidence()

    def answer(
        observed_driver,
        _session,
        fields,
        _resolver,
        _decoder,
        *,
        stack_only_nonstack_watchpoint_bound=False,
    ):
        assert stack_only_nonstack_watchpoint_bound is False
        stops.append(fields)
        observed_driver.write(
            "WRITE_BLOCK_RESPONSE",
            "single_block",
            "401000",
            "401010",
            "1" * 64,
            "2" * 64,
            "3" * 64,
            "7b7d0a",
            resume=True,
        )
        return object()

    monkeypatch.setattr(
        live_transport,
        "_answer_asan_write_stop",
        answer,
    )
    result = live_transport._parse_resolver_causality_trace(
        driver,
        plan=plan,
        expected_pid=41,
        write_session=Session(),
        write_request_resolver=lambda _rip, _object, _bias, _deadline: (
            0,
            0x401000,
            0x401010,
            "4" * 64,
        ),
        write_decoder=lambda _request, _deadline: object(),
        write_transcript_consumer=consumed.append,
    )

    assert stops == [(
        f"{41:x}", "401000", "0", "400000",
        *_write_stop_register_fields(0x401000),
    )]
    assert terminal == [result.root_entry_runtime_address]
    assert len(consumed) == 1
    assert consumed[0].canonical_bytes() == b"exact-write-transcript"
    assert driver.resume_commands == 1
    assert transport.writes[0].startswith(b"WRITE_BLOCK_RESPONSE\tv5d9r\t")


def test_driver_services_write_stop_before_boot_ready() -> None:
    incoming = [
        (
            "\t".join((
                "WRITE_BLOCK_STOP",
                "v5d9r",
                NONCE,
                "a" * 64,
                "0000000000000000",
                f"{41:x}",
                "401000",
                "0",
                "400000",
                *_write_stop_register_fields(0x401000),
            )) + "\n"
        ).encode("ascii"),
        (
            "\t".join((
                "BOOT_READY",
                "v5d9r",
                NONCE,
                "a" * 64,
                "0000000000000002",
                f"{41:x}",
                "1",
                "b" * 64,
                "c" * 64,
                _text("6.8.0"),
                _text("x86_64"),
            )) + "\n"
        ).encode("ascii"),
    ]
    transport = ScriptedTransport(incoming)
    driver = live_transport._Driver(
        transport,
        nonce=NONCE,
        plan_sha256="a" * 64,
        version="v5d9r",
        deadline=time.monotonic() + 5.0,
        clock=time.monotonic,
    )
    stops: list[tuple[str, ...]] = []

    def answer(fields: tuple[str, ...]) -> None:
        stops.append(fields)
        driver.write(
            "WRITE_BLOCK_RESPONSE",
            "single_block",
            "401000",
            "401010",
            "1" * 64,
            "2" * 64,
            "3" * 64,
            "7b7d0a",
            resume=True,
        )

    driver.interleaved_write_stop = answer
    ready = driver.read("BOOT_READY", 6)

    assert stops == [(
        f"{41:x}", "401000", "0", "400000",
        *_write_stop_register_fields(0x401000),
    )]
    assert ready[0] == f"{41:x}"
    assert driver.resume_commands == 1
    assert transport.writes[0].startswith(b"WRITE_BLOCK_RESPONSE\tv5d9r\t")


def test_asan_write_lane_has_bounded_larger_wire_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    incoming = [
        (
            "\t".join((
                "WRITE_BLOCK_STOP", "v5d9r", NONCE, "a" * 64,
                "0000000000000000", f"{41:x}", "401000", "0", "400000",
                *_write_stop_register_fields(0x401000),
            )) + "\n"
        ).encode("ascii")
    ]
    driver = live_transport._Driver(
        ScriptedTransport(incoming),
        nonce=NONCE,
        plan_sha256="a" * 64,
        version="v5d9r",
        deadline=time.monotonic() + 5.0,
        clock=time.monotonic,
    )
    driver.interleaved_write_stop = lambda _fields: None

    assert driver.max_wire_bytes == live_transport._MAX_ASAN_WRITE_WIRE_BYTES
    assert driver.max_frames == live_transport._MAX_ASAN_WRITE_FRAMES
    assert driver.max_frames == (
        live_transport._MAX_FRAMES
        + 2 * live_transport._MAX_ASAN_WRITE_STOPS
    )
    monkeypatch.setattr(live_transport, "_MAX_ASAN_WRITE_STOPS", 0)
    with pytest.raises(LiveTraceTransportError, match="write-stop capacity"):
        driver.read("BOOT_READY", 6)

    ordinary = live_transport._Driver(
        ScriptedTransport([]),
        nonce=NONCE,
        plan_sha256="a" * 64,
        version="v5d9l",
        deadline=time.monotonic() + 5.0,
        clock=time.monotonic,
    )
    assert ordinary.max_wire_bytes == live_transport._MAX_WIRE_BYTES
    assert ordinary.max_frames == live_transport._MAX_FRAMES


def test_asan_extension_selects_exact_outer_wire_version() -> None:
    plan = object()
    assert live_transport._asan_extension_version(plan, False) == "v5d9m"
    assert live_transport._asan_extension_version(plan, True) == "v5d9r"
    assert live_transport._asan_extension_version(None, False) is None
    with pytest.raises(ValueError, match="requires its monitor plan"):
        live_transport._asan_extension_version(None, True)


def test_write_request_resolver_uses_retained_boundary_load_bias() -> None:
    boundary = live_transport._PreRelocationBoundaryWire(
        41,
        0x7000,
        0x8000,
        1,
        (
            SimpleNamespace(load_bias=0),
            SimpleNamespace(load_bias=0x70000000),
        ),
        (),
        (),
    )
    observed = []

    resolved = live_transport._resolve_asan_write_request(
        lambda rip, object_index, load_bias, deadline: (
            observed.append((rip, object_index, load_bias, deadline)),
            (0x1234, 0x1240, "4" * 64),
        )[1],
        boundary,
        0x70001234,
        1,
        0x70000000,
        time.monotonic() + 5,
    )

    assert resolved == (0x70000000, 0x1234, 0x1240, "4" * 64)
    assert observed[0][:3] == (0x70001234, 1, 0x70000000)


def test_bootstrap_write_resolver_uses_current_reported_load_bias() -> None:
    observed = []

    resolved = live_transport._resolve_asan_write_request_from_reported_bias(
        lambda rip, object_index, load_bias, deadline: (
            observed.append((rip, object_index, load_bias, deadline)),
            (0x1234, 0x1240, "4" * 64),
        )[1],
        0x71001234,
        1,
        0x71000000,
        time.monotonic() + 5,
    )

    assert resolved == (0x71000000, 0x1234, 0x1240, "4" * 64)
    assert observed[0][:3] == (0x71001234, 1, 0x71000000)


def test_write_request_resolver_rejects_reported_boundary_bias_mismatch() -> None:
    boundary = live_transport._PreRelocationBoundaryWire(
        41,
        0x7000,
        0x8000,
        1,
        (SimpleNamespace(load_bias=0x70000000),),
        (),
        (),
    )
    called = []

    with pytest.raises(
        LiveTraceTransportError,
        match="retained load bias differs",
    ):
        live_transport._resolve_asan_write_request(
            lambda *_args: called.append(True),
            boundary,
            0x71001234,
            0,
            0x71000000,
            time.monotonic() + 5,
        )
    assert called == []


@pytest.mark.parametrize("object_index", (-1, 2))
def test_write_request_resolver_rejects_unretained_object(
    object_index: int,
) -> None:
    boundary = live_transport._PreRelocationBoundaryWire(
        41,
        0x7000,
        0x8000,
        1,
        (SimpleNamespace(load_bias=0),),
        (),
        (),
    )
    with pytest.raises(
        LiveTraceTransportError,
        match="retained object",
    ):
        live_transport._resolve_asan_write_request(
            lambda *_args: (1, 2, "4" * 64),
            boundary,
            0x401000,
            object_index,
            0,
            time.monotonic() + 5,
        )


def _asan_writer_wire_fixture(*, write_trap_code: int = 4):
    plan = object.__new__(
        asan_writer_plan.AsanInterceptorWriterMonitorPlan
    )
    registrations = tuple(
        SimpleNamespace(
            runtime_slot_address=0xA80000 + ordinal * 8,
            writer_return_runtime_address=0x430005 + ordinal * 16,
        )
        for ordinal in range(11)
    )
    for name, value in {
        "registrations": registrations,
        "registration_count": 11,
        "slot_count": 11,
        "writer_post_store_rips": (0x4F997A, 0x4F99A6),
        "plan_sha256": "b" * 64,
    }.items():
        object.__setattr__(plan, name, value)
    frames: list[tuple[str, tuple[str, ...]]] = [(
        "ASAN_WRITER_BEGIN",
        (plan.plan_sha256, _uint(11)),
    )]
    for ordinal, registration in enumerate(registrations):
        frames.append((
            "ASAN_WRITER_ROW",
            (
                _uint(ordinal),
                _uint(registration.runtime_slot_address),
                _uint(registration.writer_return_runtime_address),
                _uint(0x700000 + ordinal * 16),
                _uint(plan.writer_post_store_rips[ordinal & 1]),
                _uint(128),
                _uint(write_trap_code),
            ),
        ))
    frames.append(("ASAN_WRITER_END", (_uint(11), _uint(11))))
    incoming = [
        (
            "\t".join((
                kind,
                "v5d9m",
                NONCE,
                "a" * 64,
                f"{sequence:016x}",
                *fields,
            )) + "\n"
        ).encode("ascii")
        for sequence, (kind, fields) in enumerate(frames)
    ]
    return plan, incoming


@pytest.mark.parametrize("write_trap_code", (2, 4))
def test_asan_writer_wire_parser_binds_exact_plan_and_rows(
    monkeypatch: pytest.MonkeyPatch,
    write_trap_code: int,
) -> None:
    plan, incoming = _asan_writer_wire_fixture(
        write_trap_code=write_trap_code
    )
    monkeypatch.setattr(
        asan_writer_plan.AsanInterceptorWriterMonitorPlan,
        "canonical_bytes",
        lambda self: b"asan-writer-monitor-plan",
    )
    driver = live_transport._Driver(
        ScriptedTransport(incoming),
        nonce=NONCE,
        plan_sha256="a" * 64,
        version="v5d9m",
        deadline=time.monotonic() + 5.0,
        clock=time.monotonic,
    )

    result = live_transport._parse_asan_writer_runtime(
        driver, plan=plan
    )

    assert len(result) == 11
    assert [row.ordinal for row in result] == list(range(11))
    assert all(row.written_value > 0 for row in result)
    assert all(
        row.write_trap_code == write_trap_code for row in result
    )


def test_asan_writer_write_trap_contract_is_exact() -> None:
    assert live_transport.ASAN_WRITER_WRITE_TRAP_CODES == frozenset((2, 4))


@pytest.mark.parametrize(
    ("line_index", "field_index", "replacement", "message"),
    (
        (0, 5, "c" * 64, "plan digest differs"),
        (0, 6, _uint(10), "header count differs"),
        (1, 5, _uint(1), "observation differs: ordinal"),
        (1, 6, _uint(0xA90000), "observation differs: slot"),
        (1, 7, _uint(0x440005), "observation differs: return"),
        (1, 8, _uint(0), "hard capacity"),
        (1, 9, _uint(0x4F9980), "observation differs: post-store RIP"),
        (1, 10, _uint(2), "observation differs: entry trap"),
        (
            1,
            11,
            _uint(1),
            r"observation differs: write trap \(got 1, expected 2 or 4\)",
        ),
        (12, 6, _uint(10), "terminal counts differ"),
    ),
)
def test_asan_writer_wire_parser_rejects_spliced_evidence(
    monkeypatch: pytest.MonkeyPatch,
    line_index: int,
    field_index: int,
    replacement: str,
    message: str,
) -> None:
    plan, incoming = _asan_writer_wire_fixture()
    monkeypatch.setattr(
        asan_writer_plan.AsanInterceptorWriterMonitorPlan,
        "canonical_bytes",
        lambda self: b"asan-writer-monitor-plan",
    )
    fields = incoming[line_index].decode("ascii").rstrip("\n").split("\t")
    fields[field_index] = replacement
    incoming[line_index] = ("\t".join(fields) + "\n").encode("ascii")
    driver = live_transport._Driver(
        ScriptedTransport(incoming),
        nonce=NONCE,
        plan_sha256="a" * 64,
        version="v5d9m",
        deadline=time.monotonic() + 5.0,
        clock=time.monotonic,
    )
    with pytest.raises(LiveTraceTransportError, match=message):
        live_transport._parse_asan_writer_runtime(driver, plan=plan)


def _snapshot(transcript: Transcript, snapshot: RuntimeSnapshot, copy: str) -> None:
    transcript.receive(
        "SNAP_BEGIN",
        copy,
        _uint(snapshot.tracee_pid),
        _uint(snapshot.start_time_ticks),
        _text(snapshot.executable.target),
        snapshot.executable.device,
        _uint(snapshot.executable.inode),
        snapshot.executable.sha256,
        _uint(len(snapshot.maps)),
        _uint(len(snapshot.tids)),
        _uint(len(snapshot.fds)),
    )
    transcript.receive(
        "CRED",
        copy,
        *_credential_fields(snapshot.credentials),
    )
    for index, row in enumerate(snapshot.maps):
        transcript.receive(
            "MAP",
            copy,
            _uint(index),
            _uint(row.start),
            _uint(row.end),
            row.permissions,
            _uint(row.file_offset),
            row.device,
            _uint(row.inode),
            _text(row.path),
        )
    for index, tid in enumerate(snapshot.tids):
        transcript.receive("TID", copy, _uint(index), _uint(tid))
    for index, row in enumerate(snapshot.fds):
        transcript.receive(
            "FD",
            copy,
            _uint(index),
            _uint(row.number),
            _text(row.target),
            _uint(row.flags),
            row.device,
            _uint(row.inode),
        )
    transcript.receive("SNAP_END", copy)


def _entry_fields(entry: TraceEntry) -> tuple[str, ...]:
    return (
        _uint(entry.tid),
        _uint(entry.rip_before),
        _uint(entry.rip_after),
        _uint(entry.rsp_before),
        _uint(entry.rsp_after),
        _uint(entry.ssp_before),
        _uint(entry.ssp_after),
        _uint(entry.stack_return_rip),
        _uint(entry.shadow_return_rip),
        entry.byte_digest,
    )


def _startup_evidence_for(
    plan,
) -> tuple[OrderedStartupTransition, MainEntryAnchor]:
    policy = plan.ordered_startup_policy
    assert policy is not None
    bias = 0x700000000000
    startup = OrderedStartupTransition(
        tid=17,
        rip_before=policy.root_call_rip,
        rip_after=bias + policy.libc_start_main_offset,
        rsp_before=0x7FFF00001000,
        rsp_after=0x7FFF00000FF8,
        ssp_before=0x7FFF10001000,
        ssp_after=0x7FFF10000FF8,
        rbp_after=0,
        stack_return_rip=policy.root_return_rip,
        shadow_return_rip=policy.root_return_rip,
        libc_load_bias=bias,
        root_block_sha256=policy.root_block_sha256,
    )
    main = MainEntryAnchor(
        tid=17,
        rip=policy.caller_rip,
        rsp=0x7FFF00000EF8,
        ssp=startup.ssp_after - 16,
        rbp=0x7FFF00000F90,
        stack_return_rip=bias + policy.main_return_offset,
        shadow_main_return_rip=bias + policy.main_return_offset,
        shadow_helper_return_rip=bias + policy.helper_return_offset,
        shadow_root_return_rip=policy.root_return_rip,
        libc_rbp=0x7FFF00000FF0,
        helper_return_rip=bias + policy.helper_return_offset,
        libc_saved_rbp=0,
        libc_return_rip=policy.root_return_rip,
        libc_load_bias=bias,
    )
    return startup, main


def _startup_fields(startup: OrderedStartupTransition) -> tuple[str, ...]:
    return (
        _uint(startup.tid),
        _uint(startup.rip_before),
        _uint(startup.rip_after),
        _uint(startup.rsp_before),
        _uint(startup.rsp_after),
        _uint(startup.ssp_before),
        _uint(startup.ssp_after),
        _uint(startup.rbp_after),
        _uint(startup.stack_return_rip),
        _uint(startup.shadow_return_rip),
        _uint(startup.libc_load_bias),
        startup.root_block_sha256,
    )


def _main_entry_fields(
    main: MainEntryAnchor,
    policy_sha256: str,
) -> tuple[str, ...]:
    return (
        _uint(main.tid),
        _uint(main.rip),
        _uint(main.rsp),
        _uint(main.ssp),
        _uint(main.rbp),
        _uint(main.stack_return_rip),
        _uint(main.shadow_main_return_rip),
        _uint(main.shadow_helper_return_rip),
        _uint(main.shadow_root_return_rip),
        _uint(main.libc_rbp),
        _uint(main.helper_return_rip),
        _uint(main.libc_saved_rbp),
        _uint(main.libc_return_rip),
        _uint(main.libc_load_bias),
        policy_sha256,
    )


def _stop_fields(stop: TraceStop) -> tuple[str, ...]:
    return (
        _uint(stop.tid),
        _uint(stop.rip),
        _uint(stop.rsp),
        _uint(stop.ssp),
    )


def _credential_fields(credentials: RuntimeCredentials) -> tuple[str, ...]:
    return (
        *(_uint(value) for value in credentials.uids),
        *(_uint(value) for value in credentials.gids),
        _uint(len(credentials.supplementary_groups)),
        _uint(credentials.cap_inheritable),
        _uint(credentials.cap_permitted),
        _uint(credentials.cap_effective),
        _uint(credentials.cap_bounding),
        _uint(credentials.cap_ambient),
        _uint(credentials.no_new_privs),
        _uint(credentials.seccomp_mode),
        _uint(credentials.seccomp_filters),
    )


def _supervisor_credentials(*, object_policy: bool = False) -> RuntimeCredentials:
    capabilities = 0x10000080024 if object_policy else 0x80024
    return RuntimeCredentials(
        uids=(0, 0, 0, 0),
        gids=(0, 0, 0, 0),
        supplementary_groups=(),
        cap_inheritable=0,
        cap_permitted=capabilities,
        cap_effective=capabilities,
        cap_bounding=capabilities,
        cap_ambient=0,
        no_new_privs=1,
        seccomp_mode=2,
        seccomp_filters=1,
    )


def test_supervisor_profile_scopes_checkpoint_restore_to_object_v4() -> None:
    legacy = _supervisor_credentials()
    object_bound = _supervisor_credentials(object_policy=True)

    assert live_transport._LEGACY_PARENT_CAPABILITIES == 0x80024
    assert live_transport._OBJECT_PARENT_CAPABILITIES == 0x10000080024
    assert legacy.cap_effective == 0x80024
    assert legacy.cap_bounding == 0x80024
    assert object_bound.cap_effective == 0x10000080024
    assert object_bound.cap_bounding == 0x10000080024


def _ready(transcript: Transcript, snapshot: RuntimeSnapshot) -> None:
    transcript.receive(
        "READY",
        _uint(snapshot.tracee_pid),
        "1",
        transcript.plan.elf_sha256,
        transcript.plan.launcher_sha256,
        _text("6.17.0-35-generic"),
        _text("x86_64"),
    )
    transcript.receive(
        "PARENT_CRED",
        *_credential_fields(
            _supervisor_credentials(
                object_policy=transcript.plan.live_object_policy is not None
            )
        ),
    )
    if transcript.plan.ordered_startup_policy is not None:
        startup, main = _startup_evidence_for(transcript.plan)
        transcript.receive("STARTUP_CALL", *_startup_fields(startup))
        transcript.receive(
            "MAIN_ENTRY",
            *_main_entry_fields(
                main,
                transcript.plan.ordered_startup_policy.policy_sha256,
            ),
        )
    transcript.receive(
        "OUTER_CALL",
        *_entry_fields(
            caller_entry_for(
                rip_before=transcript.plan.caller_call_rip,
                rip_after=transcript.plan.wrapper_rip,
                stack_return_rip=transcript.plan.caller_return_rip,
                shadow_return_rip=transcript.plan.caller_return_rip,
            )
        ),
    )


def _memory_exchange(
    transcript: Transcript,
    address: int,
    payload: bytes,
) -> None:
    transcript.send("READ", _uint(address), _uint(len(payload)))
    transcript.receive(
        "MEM",
        _uint(address),
        _uint(len(payload)),
        payload.hex(),
    )


def _success_transcript(
    plan,
    snapshot: RuntimeSnapshot,
    *,
    second_snapshot: RuntimeSnapshot | None = None,
    entry: TraceEntry | None = None,
    stop: TraceStop | None = None,
    done: tuple[str, str, str, str] = ("1", "1", "1", "1"),
) -> Transcript:
    transcript = Transcript(plan)
    _ready(transcript, snapshot)
    _snapshot(transcript, snapshot, "a")
    _snapshot(transcript, second_snapshot or snapshot, "b")
    _memory_exchange(transcript, WRAPPER, CALL_BYTES)
    transcript.send(
        "TRUSTED_CALL",
        _uint(plan.call_rip),
        _uint(plan.target_entry_rip),
        _uint(plan.root_return_rip),
    )
    transcript.receive("ENTRY", *_entry_fields(entry or entry_for()))
    _memory_exchange(transcript, WRAPPER, CALL_BYTES)
    _memory_exchange(transcript, TARGET, TARGET_BYTES)
    transcript.send("SINGLEBLOCK", _uint(snapshot.tracee_pid), _uint(TARGET))
    transcript.receive("STOP", *_stop_fields(stop or root_return_stop()))
    transcript.send("FINISH")
    transcript.receive("DONE", *done)
    return transcript


def _attach_test_object_policy(plan):
    manifest, _held, _maps, _old_kernel = clean_object_evidence()
    vdso = b"v" * 0x2000
    kernel = RuntimeKernelExecPolicy(
        0x2000,
        hashlib.sha256(vdso).hexdigest(),
        "r-xp",
        "--xp",
    )
    policy = SimpleNamespace(
        manifest=manifest,
        expected_closure_sha256=manifest.digest(),
        kernel_policy=kernel,
        expected_kernel_policy_sha256=kernel.digest(),
        kernel_release="6.17.0-35-generic",
        machine="x86_64",
        root_path="/sbx/app",
    )
    object.__setattr__(plan, "live_object_policy", policy)
    return policy, vdso


def _object_snapshot(plan, *, writable: bool = False) -> RuntimeSnapshot:
    manifest, held_objects, object_maps, _kernel = clean_object_evidence()
    maps = tuple(
        sorted(
            RuntimeMap(
                row.start,
                row.end,
                row.permissions,
                row.file_offset,
                row.device,
                row.inode,
                row.path,
            )
            for row in object_maps
        )
    )
    fds = (
        RuntimeFd(
            3,
            manifest.objects[0].canonical_path,
            os.O_RDWR,
            held_objects[0].device,
            held_objects[0].inode,
        ),
    ) if writable else ()
    return RuntimeSnapshot(
        17,
        123_456,
        RuntimeExecutable(
            manifest.objects[0].canonical_path,
            held_objects[0].device,
            held_objects[0].inode,
            plan.elf_sha256,
        ),
        maps,
        (17,),
        fds,
        credentials=clean_snapshot(plan).credentials,
    )


def _object_evidence_frames(
    transcript: Transcript,
    snapshot: RuntimeSnapshot,
) -> None:
    policy = transcript.plan.live_object_policy
    _manifest, held_objects, object_maps, _kernel = clean_object_evidence()
    evidence_rows = [row for row in object_maps if row.has_map_file_evidence]
    transcript.receive(
        "OBJ_BEGIN",
        policy.expected_closure_sha256,
        policy.expected_kernel_policy_sha256,
        _uint(len(held_objects)),
        _uint(len(evidence_rows)),
    )
    for row in held_objects:
        transcript.receive(
            "HELD_OBJECT",
            _uint(row.object_index),
            _text(row.canonical_path),
            row.sha256,
            _uint(row.size),
            row.device,
            _uint(row.inode),
            _uint(row.descriptor_number),
        )
    for row in evidence_rows:
        map_index = next(
            index
            for index, snapshot_row in enumerate(snapshot.maps)
            if (snapshot_row.start, snapshot_row.end) == (row.start, row.end)
        )
        object_index = next(
            item.object_index
            for item in held_objects
            if (item.device, item.inode) == (row.device, row.inode)
        )
        transcript.receive(
            "OBJECT_MAP",
            _uint(map_index),
            _uint(object_index),
            _uint(row.map_file_descriptor),
            row.map_file_device,
            _uint(row.map_file_inode),
            _uint(row.map_file_size),
            row.map_file_sha256,
        )
    transcript.receive(
        "OBJ_END",
        _uint(len(held_objects)),
        _uint(len(evidence_rows)),
    )


class _HashDriver:
    def __init__(
        self,
        objects: tuple[bytes, ...],
        memory: dict[int, bytes],
    ) -> None:
        self.objects = objects
        self.memory = memory
        self.object_reads: list[tuple[int, int, int]] = []
        self.memory_reads: list[tuple[int, int]] = []

    def read_object(self, index: int, offset: int, size: int) -> bytes:
        assert 0 < size <= 4096
        self.object_reads.append((index, offset, size))
        return self.objects[index][offset:offset + size]

    def read_memory(self, address: int, size: int) -> bytes:
        assert 0 < size <= 4096
        self.memory_reads.append((address, size))
        for start, data in self.memory.items():
            if start <= address and address + size <= start + len(data):
                offset = address - start
                return data[offset:offset + size]
        raise AssertionError("unexpected memory read")


def _hash_fixture(plan, *, writable: bool = False):
    policy, vdso = _attach_test_object_policy(plan)
    snapshot = _object_snapshot(plan, writable=writable)
    _manifest, held_objects, object_maps, _kernel = clean_object_evidence()
    objects = tuple(
        bytes((index * 37 + offset) % 251 for offset in range(item.size))
        for index, item in enumerate(held_objects)
    )
    evidence: list[live_transport._MapFileEvidence] = []
    memory: dict[int, bytes] = {VDSO_START: vdso}
    for row in object_maps:
        if not row.has_map_file_evidence:
            continue
        map_index = next(
            index
            for index, raw in enumerate(snapshot.maps)
            if (raw.start, raw.end) == (row.start, row.end)
        )
        object_index = next(
            item.object_index
            for item in held_objects
            if (item.device, item.inode) == (row.device, row.inode)
        )
        evidence.append(
            live_transport._MapFileEvidence(
                map_index,
                object_index,
                row.map_file_descriptor,
                row.map_file_device,
                row.map_file_inode,
                row.map_file_size,
                row.map_file_sha256,
            )
        )
        raw = snapshot.maps[map_index]
        memory[raw.start] = objects[object_index][
            raw.file_offset:raw.file_offset + raw.end - raw.start
        ]
    driver = _HashDriver(objects, memory)
    return policy, snapshot, held_objects, tuple(evidence), driver


def _v4_hash_transcript(plan, *, writable: bool = False):
    policy, snapshot, _held_objects, evidence, driver = _hash_fixture(
        plan, writable=writable
    )
    transcript = Transcript(plan)
    _ready(transcript, snapshot)
    _snapshot(transcript, snapshot, "a")
    _object_evidence_frames(transcript, snapshot)
    _snapshot(transcript, snapshot, "b")
    by_map = {row.map_index: row for row in evidence}
    for index, row in enumerate(snapshot.maps):
        item = by_map.get(index)
        if item is not None and "x" in row.permissions:
            cursor = 0
            span = row.end - row.start
            while cursor < span:
                size = min(4096, span - cursor)
                offset = row.file_offset + cursor
                payload = driver.objects[item.object_index][offset:offset + size]
                transcript.send(
                    "READ_OBJECT",
                    _uint(item.object_index),
                    _uint(offset),
                    _uint(size),
                )
                transcript.receive(
                    "OBJECT_MEM",
                    _uint(item.object_index),
                    _uint(offset),
                    _uint(size),
                    payload.hex(),
                )
                cursor += size
            cursor = 0
            while cursor < span:
                size = min(4096, span - cursor)
                _memory_exchange(
                    transcript,
                    row.start + cursor,
                    driver.memory[row.start][cursor:cursor + size],
                )
                cursor += size
        elif row.path == "[vdso]":
            cursor = 0
            span = row.end - row.start
            while cursor < span:
                size = min(4096, span - cursor)
                _memory_exchange(
                    transcript,
                    row.start + cursor,
                    driver.memory[row.start][cursor:cursor + size],
                )
                cursor += size
    return policy, snapshot, transcript


def _kinds(lines: list[bytes]) -> list[bytes]:
    return [line.split(b"\t", 1)[0] for line in lines]


def test_success_binds_snapshots_call_memory_step_and_cleanup(
    held,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    snapshot = clean_snapshot(plan)
    transcript = _success_transcript(plan, snapshot)
    transport = ScriptedTransport(
        transcript.incoming,
        expected_writes=transcript.writes,
    )

    result = run_live_trace_transport(
        plan,
        transport,
        nonce=NONCE,
        timeout_seconds=5.0,
    )

    assert result.verdict.clear is True
    assert result.verdict.steps == 1
    assert result.supervisor_credentials == _supervisor_credentials()
    assert result.candidate_credentials == snapshot.credentials
    assert result.outer_call_transition == caller_entry_for()
    assert result.cleanup_evidence == LiveTraceCleanupEvidence(
        True, True, True, True
    )
    assert _kinds(transport.writes) == [
        b"READ",
        b"TRUSTED_CALL",
        b"READ",
        b"READ",
        b"SINGLEBLOCK",
        b"FINISH",
    ]
    assert not transport.incoming
    assert transport.expected_writes is not None
    assert not transport.expected_writes


@pytest.mark.parametrize(
    "values",
    (
        (False, True, True, True),
        (True, False, True, True),
        (True, True, False, True),
        (True, True, True, False),
        (1, True, True, True),
    ),
)
def test_cleanup_evidence_requires_four_exact_true_facts(values) -> None:
    with pytest.raises(ValueError, match="exactly true"):
        LiveTraceCleanupEvidence(*values)


def _v4_evidence_prefix(plan):
    _attach_test_object_policy(plan)
    snapshot = _object_snapshot(plan)
    transcript = Transcript(plan)
    _ready(transcript, snapshot)
    _snapshot(transcript, snapshot, "a")
    _object_evidence_frames(transcript, snapshot)
    return snapshot, transcript


def test_live_object_policy_selects_v4_while_legacy_stays_v3(
    held,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    assert _frame(plan, 0, "READY").split(b"\t")[1] == b"v3c1"

    _attach_test_object_policy(plan)

    assert _frame(plan, 0, "READY").split(b"\t")[1] == b"v4c1"

    startup_plan = phase1d5_plan(plan_for(held, launcher))
    assert _frame(startup_plan, 0, "READY").split(b"\t")[1] == b"v5c1"

    eager_plan, _shift = eager_phase1d4_plan(plan_for(held, launcher))
    assert _frame(eager_plan, 0, "APP_EXEC_ENV").split(b"\t")[1] == b"v4e1"

    eager_startup_plan = eager_phase1d5_plan(plan_for(held, launcher))
    assert (
        _frame(eager_startup_plan, 0, "APP_EXEC_ENV").split(b"\t")[1]
        == b"v5c1"
    )


def _app_exec_environment_fields(plan, snapshot) -> tuple[str, ...]:
    evidence = eager_environment_evidence(plan, snapshot)
    return (
        _uint(evidence.schema_version),
        _uint(evidence.tracee_pid),
        _uint(evidence.start_time_ticks),
        evidence.executable_sha256,
        _uint(evidence.environment_entry_count),
        evidence.raw_environment.hex(),
        evidence.environment_sha256,
        evidence.loader_policy_sha256,
        evidence.closure_sha256,
        evidence.live_object_policy_sha256,
        _uint(int(evidence.bind_now)),
    )


def test_v4e1_parses_exact_observed_app_exec_environment(
    held,
    launcher: Path,
) -> None:
    plan, _shift = eager_phase1d4_plan(plan_for(held, launcher))
    snapshot = live_parent.RuntimeSnapshot(
        17,
        123_456,
        RuntimeExecutable(plan.runtime_app_path, "08:01", 10_000, plan.elf_sha256),
        (RuntimeMap(0x400000, 0x401000, "r-xp", 0, "08:01", 10_000, plan.runtime_app_path),),
        (17,),
        credentials=clean_snapshot(plan).credentials,
    )
    transcript = Transcript(plan)
    transcript.receive(
        "APP_EXEC_ENV",
        *_app_exec_environment_fields(plan, snapshot),
    )
    transport = ScriptedTransport(transcript.incoming)
    driver = live_transport._Driver(
        transport,
        nonce=NONCE,
        plan_sha256=plan.plan_sha256,
        version="v4e1",
        deadline=10.0,
        clock=lambda: 0.0,
    )

    evidence = live_transport._parse_app_exec_environment(driver, plan=plan)

    assert evidence.environment == plan.live_object_policy.loader_policy.environment
    assert evidence.tracee_pid == 17
    assert evidence.start_time_ticks == 123_456
    assert not transport.incoming


@pytest.mark.parametrize(
    ("field", "replacement", "match"),
    (
        (0, "2", "schema"),
        (1, "0", "pid"),
        (2, "0", "start time"),
        (3, "f" * 64, "differs"),
        (4, "2", "malformed"),
        (5, "00", "malformed"),
        (6, "f" * 64, "differs"),
        (7, "f" * 64, "differs"),
        (8, "f" * 64, "differs"),
        (9, "f" * 64, "differs"),
        (10, "0", "eager flag"),
    ),
)
def test_v4e1_rejects_every_app_exec_environment_field(
    held,
    launcher: Path,
    field: int,
    replacement: str,
    match: str,
) -> None:
    plan, _shift = eager_phase1d4_plan(plan_for(held, launcher))
    snapshot = clean_snapshot(plan)
    values = list(_app_exec_environment_fields(plan, snapshot))
    values[field] = replacement
    transcript = Transcript(plan)
    transcript.receive("APP_EXEC_ENV", *values)
    driver = live_transport._Driver(
        ScriptedTransport(transcript.incoming),
        nonce=NONCE,
        plan_sha256=plan.plan_sha256,
        version="v4e1",
        deadline=10.0,
        clock=lambda: 0.0,
    )

    with pytest.raises(LiveTraceTransportError, match=match):
        live_transport._parse_app_exec_environment(driver, plan=plan)


def test_v4e1_missing_app_exec_environment_aborts_before_ready_or_resume(
    held,
    launcher: Path,
) -> None:
    plan, _shift = eager_phase1d4_plan(plan_for(held, launcher))
    transport = ScriptedTransport([])

    with pytest.raises(LiveTraceTransportError, match="exhausted"):
        run_live_trace_transport(plan, transport, nonce=NONCE)

    assert _kinds(transport.writes) == [b"ABORT"]
    assert b"TRUSTED_CALL" not in b"".join(transport.writes)


def test_v4e1_mints_environment_seal_before_binding_or_resume(
    held,
    launcher: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan, _shift = eager_phase1d4_plan(plan_for(held, launcher))
    snapshot, object_seal = phase1d4_snapshot_and_seal(plan)
    transcript = Transcript(plan)
    transcript.receive(
        "APP_EXEC_ENV",
        *_app_exec_environment_fields(plan, snapshot),
    )
    _ready(transcript, snapshot)
    _snapshot(transcript, snapshot, "a")
    _snapshot(transcript, snapshot, "b")
    transport = ScriptedTransport(transcript.incoming)
    captured = []

    monkeypatch.setattr(
        live_transport,
        "_read_object_evidence",
        lambda *_args, **_kwargs: ((), ()),
    )
    monkeypatch.setattr(
        live_transport,
        "_validate_and_seal_runtime_objects",
        lambda *_args, **_kwargs: object_seal,
    )
    monkeypatch.setattr(
        live_transport,
        "validate_outer_call_transition",
        lambda *_args: None,
    )

    def stop_at_binding(
        _plan,
        _snapshot,
        _reader,
        *,
        object_seal,
        environment_seal,
    ):
        captured.append((object_seal, environment_seal))
        raise live_parent.LiveParentError("test stop after environment seal")

    monkeypatch.setattr(
        live_transport,
        "bind_runtime_snapshot",
        stop_at_binding,
    )

    with pytest.raises(LiveTraceTransportError, match="test stop"):
        run_live_trace_transport(plan, transport, nonce=NONCE)

    assert len(captured) == 1
    assert captured[0][0] is object_seal
    environment_seal = captured[0][1]
    assert environment_seal.snapshot_sha256 == live_parent.runtime_snapshot_digest(
        snapshot
    )
    assert environment_seal.object_seal_sha256 == object_seal.digest()
    assert environment_seal.plan_sha256 == plan.plan_sha256
    assert b"TRUSTED_CALL" not in b"".join(transport.writes)
    assert _kinds(transport.writes)[-1] == b"ABORT"


def test_v5_parses_and_validates_exact_ordered_startup_pair(
    held,
    launcher: Path,
) -> None:
    plan = phase1d5_plan(plan_for(held, launcher))
    startup, main = _startup_evidence_for(plan)
    transcript = Transcript(plan)
    transcript.receive("STARTUP_CALL", *_startup_fields(startup))
    transcript.receive(
        "MAIN_ENTRY",
        *_main_entry_fields(main, plan.ordered_startup_policy.policy_sha256),
    )
    transport = ScriptedTransport(transcript.incoming)
    driver = live_transport._Driver(
        transport,
        nonce=NONCE,
        plan_sha256=plan.plan_sha256,
        version="v5c1",
        deadline=10.0,
        clock=lambda: 0.0,
    )

    observed_startup, observed_main, observed_decoder_main_call = (
        live_transport._parse_ordered_startup_transitions(
            driver,
            plan=plan,
            expected_pid=17,
        )
    )

    assert observed_startup == startup
    assert observed_main == main
    assert observed_decoder_main_call is None
    assert not transport.incoming


@pytest.mark.parametrize(
    ("kind", "field"),
    (
        ("STARTUP_CALL", 0),
        ("STARTUP_CALL", 1),
        ("STARTUP_CALL", 8),
        ("STARTUP_CALL", 9),
        ("STARTUP_CALL", 10),
        ("MAIN_ENTRY", 5),
        ("MAIN_ENTRY", 6),
    ),
)
def test_v5_corrupt_tids_addresses_returns_and_bias_abort_before_outer_call(
    held,
    launcher: Path,
    kind: str,
    field: int,
) -> None:
    plan = phase1d5_plan(plan_for(held, launcher))
    snapshot = _object_snapshot(plan)
    transcript = Transcript(plan)
    _ready(transcript, snapshot)
    row_index = next(
        index
        for index, line in enumerate(transcript.incoming)
        if line.startswith(kind.encode() + b"\t")
    )
    fields = transcript.incoming[row_index].split(b"\t")
    fields[5 + field] = f"{int(fields[5 + field], 16) + 1:x}".encode()
    transcript.incoming[row_index] = b"\t".join(fields)
    transport = ScriptedTransport(transcript.incoming)

    with pytest.raises(LiveTraceTransportError, match="ordered-startup"):
        run_live_trace_transport(plan, transport, nonce=NONCE)

    assert _kinds(transport.writes) == [b"ABORT"]
    assert b"TRUSTED_CALL" not in b"".join(transport.writes)


def test_v5_wrong_policy_digest_aborts_before_outer_call(
    held,
    launcher: Path,
) -> None:
    plan = phase1d5_plan(plan_for(held, launcher))
    transcript = Transcript(plan)
    _ready(transcript, _object_snapshot(plan))
    main_index = next(
        index
        for index, line in enumerate(transcript.incoming)
        if line.startswith(b"MAIN_ENTRY\t")
    )
    fields = transcript.incoming[main_index].split(b"\t")
    fields[19] = b"f" * 64 + b"\n"
    transcript.incoming[main_index] = b"\t".join(fields)
    transport = ScriptedTransport(transcript.incoming)

    with pytest.raises(LiveTraceTransportError, match="policy digest"):
        run_live_trace_transport(plan, transport, nonce=NONCE)

    assert _kinds(transport.writes) == [b"ABORT"]


@pytest.mark.parametrize(
    "fault",
    (
        "missing",
        "reordered",
        "duplicate",
        "wrong_version",
        "fields",
        "noncanonical_uint",
        "noncanonical_digest",
        "replay",
    ),
)
def test_v5_startup_frames_reject_shape_order_version_and_replay_faults(
    held,
    launcher: Path,
    fault: str,
) -> None:
    plan = phase1d5_plan(plan_for(held, launcher))
    transcript = Transcript(plan)
    _ready(transcript, _object_snapshot(plan))
    startup_index = next(
        index
        for index, line in enumerate(transcript.incoming)
        if line.startswith(b"STARTUP_CALL\t")
    )
    main_index = next(
        index
        for index, line in enumerate(transcript.incoming)
        if line.startswith(b"MAIN_ENTRY\t")
    )
    startup = transcript.incoming[startup_index]
    main = transcript.incoming[main_index]
    if fault == "missing":
        del transcript.incoming[startup_index]
    elif fault == "reordered":
        transcript.incoming[startup_index], transcript.incoming[main_index] = (
            main,
            startup,
        )
    elif fault == "duplicate":
        transcript.incoming[main_index] = startup.replace(
            b"0000000000000002", b"0000000000000003", 1
        )
    elif fault == "wrong_version":
        transcript.incoming[startup_index] = startup.replace(
            b"\tv5c1\t", b"\tv4c1\t", 1
        )
    elif fault == "fields":
        pieces = startup[:-1].split(b"\t")
        transcript.incoming[startup_index] = b"\t".join(pieces[:-1]) + b"\n"
    elif fault == "noncanonical_uint":
        pieces = startup.split(b"\t")
        pieces[5] = b"011"
        transcript.incoming[startup_index] = b"\t".join(pieces)
    elif fault == "noncanonical_digest":
        pieces = startup.split(b"\t")
        pieces[16] = b"F" * 64 + b"\n"
        transcript.incoming[startup_index] = b"\t".join(pieces)
    else:
        pieces = main.split(b"\t")
        pieces[4] = b"0000000000000002"
        transcript.incoming[main_index] = b"\t".join(pieces)
    transport = ScriptedTransport(transcript.incoming)

    with pytest.raises(LiveTraceTransportError):
        run_live_trace_transport(plan, transport, nonce=NONCE)

    assert _kinds(transport.writes) == [b"ABORT"]
    assert b"TRUSTED_CALL" not in b"".join(transport.writes)


@pytest.mark.parametrize(
    ("mutation", "match"),
    (
        ("closure_pin", "digest pins"),
        ("object_count", "held object count"),
        ("held_order", "held object index"),
        ("held_fd_duplicate", "descriptors are not unique"),
        ("map_index_duplicate", "map indices"),
        ("map_identity", "differs from snapshot"),
    ),
)
def test_v4_object_frames_reject_pin_count_order_and_identity_faults(
    held,
    launcher: Path,
    monkeypatch: pytest.MonkeyPatch,
    mutation: str,
    match: str,
) -> None:
    plan = plan_for(held, launcher)
    _snapshot_value, transcript = _v4_evidence_prefix(plan)
    begin = next(
        index
        for index, line in enumerate(transcript.incoming)
        if line.startswith(b"OBJ_BEGIN\t")
    )
    held_rows = [
        index
        for index, line in enumerate(transcript.incoming)
        if line.startswith(b"HELD_OBJECT\t")
    ]
    map_rows = [
        index
        for index, line in enumerate(transcript.incoming)
        if line.startswith(b"OBJECT_MAP\t")
    ]
    if mutation == "closure_pin":
        fields = transcript.incoming[begin].split(b"\t")
        fields[5] = b"f" * 64
        transcript.incoming[begin] = b"\t".join(fields)
    elif mutation == "object_count":
        fields = transcript.incoming[begin].split(b"\t")
        fields[7] = b"1"
        transcript.incoming[begin] = b"\t".join(fields)
    elif mutation == "held_order":
        fields = transcript.incoming[held_rows[0]].split(b"\t")
        fields[5] = b"1"
        transcript.incoming[held_rows[0]] = b"\t".join(fields)
    elif mutation == "held_fd_duplicate":
        first = transcript.incoming[held_rows[0]].split(b"\t")
        second = transcript.incoming[held_rows[1]].split(b"\t")
        second[11] = first[11]
        transcript.incoming[held_rows[1]] = b"\t".join(second)
    elif mutation == "map_index_duplicate":
        first = transcript.incoming[map_rows[0]].split(b"\t")
        second = transcript.incoming[map_rows[1]].split(b"\t")
        second[5] = first[5]
        transcript.incoming[map_rows[1]] = b"\t".join(second)
    else:
        fields = transcript.incoming[map_rows[0]].split(b"\t")
        fields[9] = b"3e7"
        transcript.incoming[map_rows[0]] = b"\t".join(fields)
    transport = ScriptedTransport(transcript.incoming)
    monkeypatch.setattr(
        live_transport, "validate_outer_call_transition", lambda *_args: None
    )

    with pytest.raises(LiveTraceTransportError, match=match):
        run_live_trace_transport(plan, transport, nonce=NONCE)

    assert _kinds(transport.writes) == [b"ABORT"]
    assert b"TRUSTED_CALL" not in b"".join(transport.writes)


def test_read_object_response_must_echo_exact_index_offset_and_size(
    held,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    _attach_test_object_policy(plan)
    transcript = Transcript(plan)
    transcript.send("READ_OBJECT", "0", "1000", "4")
    transcript.receive("OBJECT_MEM", "0", "1001", "4", "00000000")
    transport = ScriptedTransport(
        transcript.incoming,
        expected_writes=transcript.writes,
    )
    driver = live_transport._Driver(
        transport,
        nonce=NONCE,
        plan_sha256=plan.plan_sha256,
        version="v4c1",
        deadline=10.0,
        clock=lambda: 0.0,
    )

    with pytest.raises(LiveTraceTransportError, match="span mismatch"):
        driver.read_object(0, 0x1000, 4)
    driver.abort()

    assert _kinds(transport.writes) == [b"READ_OBJECT", b"ABORT"]
    assert driver.object_bytes == 0


def test_v4_validates_runtime_object_seal_before_binding_or_resume(
    held,
    launcher: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = plan_for(held, launcher)
    policy, snapshot, transcript = _v4_hash_transcript(plan)
    transport = ScriptedTransport(
        transcript.incoming,
        expected_writes=transcript.writes,
    )
    captured: list[RuntimeObjectSeal] = []

    def stop_at_binding(_plan, _snapshot, _reader, *, object_seal):
        captured.append(object_seal)
        raise live_parent.LiveParentError("test stop after object seal")

    monkeypatch.setattr(live_transport, "bind_runtime_snapshot", stop_at_binding)
    monkeypatch.setattr(
        live_transport, "validate_outer_call_transition", lambda *_args: None
    )

    with pytest.raises(LiveTraceTransportError, match="test stop"):
        run_live_trace_transport(plan, transport, nonce=NONCE)

    assert len(captured) == 1
    assert captured[0].closure_sha256 == policy.expected_closure_sha256
    assert captured[0].kernel_policy == policy.kernel_policy
    assert len(captured[0].held_objects) == 2
    assert len(captured[0].maps) == len(snapshot.maps)
    assert captured[0].snapshot_pid == snapshot.tracee_pid
    assert captured[0].snapshot_start_time_ticks == snapshot.start_time_ticks
    assert captured[0].snapshot_sha256 == live_parent.runtime_snapshot_digest(
        snapshot
    )
    assert b"TRUSTED_CALL" not in b"".join(transport.writes)
    assert _kinds(transport.writes)[-1] == b"ABORT"


@pytest.mark.parametrize("fault", ("live_object", "vdso", "writable_fd"))
def test_v4_live_bytes_vdso_and_writable_fd_faults_abort_before_resume(
    held,
    launcher: Path,
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
) -> None:
    plan = plan_for(held, launcher)
    _policy, _snapshot_value, transcript = _v4_hash_transcript(
        plan, writable=fault == "writable_fd"
    )
    if fault in {"live_object", "vdso"}:
        target = 0x401000 if fault == "live_object" else VDSO_START
        row_index = next(
            index
            for index, line in enumerate(transcript.incoming)
            if line.startswith(b"MEM\t")
            and line.split(b"\t")[5] == _uint(target).encode()
        )
        fields = transcript.incoming[row_index].split(b"\t")
        payload = fields[7]
        fields[7] = (b"00" if payload[:2] != b"00" else b"ff") + payload[2:]
        transcript.incoming[row_index] = b"\t".join(fields)
    transport = ScriptedTransport(transcript.incoming)
    monkeypatch.setattr(
        live_transport, "validate_outer_call_transition", lambda *_args: None
    )

    with pytest.raises(LiveTraceTransportError, match="bijection"):
        run_live_trace_transport(plan, transport, nonce=NONCE)

    assert b"TRUSTED_CALL" not in b"".join(transport.writes)
    assert _kinds(transport.writes)[-1] == b"ABORT"


@pytest.mark.parametrize("field", (6, 7, 9, 12, 13, 14))
def test_forged_outer_call_transition_aborts_before_inner_resume(
    held,
    launcher: Path,
    field: int,
) -> None:
    plan = plan_for(held, launcher)
    snapshot = clean_snapshot(plan)
    transcript = _success_transcript(plan, snapshot)
    caller_index = next(
        index
        for index, line in enumerate(transcript.incoming)
        if line.startswith(b"OUTER_CALL\t")
    )
    fields = transcript.incoming[caller_index].split(b"\t")
    fields[field] = b"1" if field != 14 else b"0" * 64 + b"\n"
    transcript.incoming[caller_index] = b"\t".join(fields)
    transport = ScriptedTransport(transcript.incoming)

    with pytest.raises(LiveTraceTransportError, match="OUTER_CALL|outer CALL"):
        run_live_trace_transport(plan, transport, nonce=NONCE)

    assert _kinds(transport.writes) == [b"ABORT"]


def test_launcher_is_reattested_before_ready_and_after_done(
    held,
    launcher: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = plan_for(held, launcher)
    snapshot = clean_snapshot(plan)
    transcript = _success_transcript(plan, snapshot)
    transport = ScriptedTransport(transcript.incoming)
    calls: list[tuple[int, int, int]] = []
    descriptor_calls: list[tuple[int, object, object]] = []
    real_read_descriptor = live_parent._read_bound_descriptor

    def record_descriptor(fd, path, **kwargs):
        descriptor_calls.append(
            (fd, kwargs.get("expected_identity"), kwargs.get("expected_digest"))
        )
        return real_read_descriptor(fd, path, **kwargs)

    def record_attestation(candidate) -> None:
        calls.append(
            (transport.reads, len(transport.writes), len(transport.incoming))
        )
        live_parent.attest_launcher(candidate)

    monkeypatch.setattr(
        live_parent,
        "_read_bound_descriptor",
        record_descriptor,
    )
    monkeypatch.setattr(live_transport, "attest_launcher", record_attestation)

    result = run_live_trace_transport(plan, transport, nonce=NONCE)

    assert result.verdict.clear is True
    assert calls[0] == (0, 0, len(transcript.incoming))
    assert calls[1] == (
        transport.reads,
        len(transport.writes),
        0,
    )
    assert _kinds(transport.writes)[-1] == b"FINISH"
    launcher_hold = plan._launcher_hold
    assert launcher_hold is not None
    launcher_descriptor_calls = [
        call for call in descriptor_calls if call[2] is not None
    ]
    # Transport boundaries plus pre/post callback checks in snapshot binding
    # and trace-session entry each re-attest the held launcher capability.
    assert len(launcher_descriptor_calls) == 6
    assert launcher_descriptor_calls == [
        (launcher_hold._fd, plan.launcher_identity, plan.launcher_sha256)
    ] * 6


def test_launcher_drift_before_ready_aborts_without_reading(
    held,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    snapshot = clean_snapshot(plan)
    transcript = _success_transcript(plan, snapshot)
    transport = ScriptedTransport(transcript.incoming)
    launcher.chmod(0o755)
    try:
        with pytest.raises(LiveTraceTransportError, match="launcher changed"):
            run_live_trace_transport(plan, transport, nonce=NONCE)
    finally:
        launcher.chmod(0o555)

    assert transport.reads == 0
    assert _kinds(transport.writes) == [b"ABORT"]


def test_launcher_drift_after_done_rejects_completed_protocol(
    held,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    snapshot = clean_snapshot(plan)
    transcript = _success_transcript(plan, snapshot)

    class MutatingTransport(ScriptedTransport):
        def write(self, payload: bytes, deadline: float) -> None:
            super().write(payload, deadline)
            if payload.startswith(b"FINISH\t"):
                launcher.chmod(0o755)

    transport = MutatingTransport(transcript.incoming)
    try:
        with pytest.raises(LiveTraceTransportError, match="launcher changed"):
            run_live_trace_transport(plan, transport, nonce=NONCE)
    finally:
        launcher.chmod(0o555)

    assert not transport.incoming
    assert _kinds(transport.writes)[-2:] == [b"FINISH", b"ABORT"]


@pytest.mark.parametrize(
    "drift",
    (
        lambda snapshot: replace(snapshot, start_time_ticks=123_457),
        lambda snapshot: replace(
            snapshot,
            executable=replace(snapshot.executable, target="/proc/self/fd/8"),
        ),
        lambda snapshot: replace(snapshot, fds=()),
    ),
)
def test_snapshot_drift_aborts_before_any_resume(
    held,
    launcher: Path,
    drift,
) -> None:
    plan = plan_for(held, launcher)
    snapshot = clean_snapshot(plan)
    changed = drift(snapshot)
    if changed == snapshot:
        changed = replace(snapshot, start_time_ticks=snapshot.start_time_ticks + 1)
    transcript = Transcript(plan)
    _ready(transcript, snapshot)
    _snapshot(transcript, snapshot, "a")
    _snapshot(transcript, changed, "b")
    transport = ScriptedTransport(transcript.incoming)

    with pytest.raises(LiveTraceTransportError, match="snapshot copies differ"):
        run_live_trace_transport(plan, transport, nonce=NONCE)

    assert _kinds(transport.writes) == [b"ABORT"]
    assert b"\t" + ABORT_REASON_HEX.encode() + b"\n" in transport.writes[0]


@pytest.mark.parametrize(
    "credentials",
    (
        replace(_supervisor_credentials(), cap_effective=0),
        replace(_supervisor_credentials(), uids=(1, 0, 0, 0)),
    ),
)
def test_supervisor_credential_profile_drift_aborts_before_any_resume(
    held,
    launcher: Path,
    credentials: RuntimeCredentials,
) -> None:
    plan = plan_for(held, launcher)
    snapshot = clean_snapshot(plan)
    transcript = Transcript(plan)
    _ready(transcript, snapshot)
    transcript.incoming[1] = _frame(
        plan,
        1,
        "PARENT_CRED",
        *_credential_fields(credentials),
    )
    transport = ScriptedTransport(transcript.incoming)

    with pytest.raises(
        LiveTraceTransportError,
        match="supervisor credentials differ from the fixed profile",
    ):
        run_live_trace_transport(plan, transport, nonce=NONCE)

    assert _kinds(transport.writes) == [b"ABORT"]
    assert b"TRUSTED_CALL" not in b"".join(transport.writes)
    assert b"SINGLEBLOCK" not in b"".join(transport.writes)


def test_candidate_seccomp_filter_drift_aborts_before_any_resume(
    held,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    snapshot = clean_snapshot(plan)
    changed = replace(
        snapshot,
        credentials=replace(
            snapshot.credentials,
            seccomp_filters=snapshot.credentials.seccomp_filters + 1,
        ),
    )
    transcript = Transcript(plan)
    _ready(transcript, snapshot)
    _snapshot(transcript, changed, "a")
    transport = ScriptedTransport(transcript.incoming)

    with pytest.raises(
        LiveTraceTransportError,
        match="candidate seccomp filter count differs from supervisor delta",
    ):
        run_live_trace_transport(plan, transport, nonce=NONCE)

    assert _kinds(transport.writes) == [b"ABORT"]
    assert b"TRUSTED_CALL" not in b"".join(transport.writes)
    assert b"SINGLEBLOCK" not in b"".join(transport.writes)


def test_second_snapshot_credential_drift_aborts_before_any_resume(
    held,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    snapshot = clean_snapshot(plan)
    changed = replace(
        snapshot,
        credentials=replace(snapshot.credentials, cap_ambient=1),
    )
    transcript = Transcript(plan)
    _ready(transcript, snapshot)
    _snapshot(transcript, snapshot, "a")
    _snapshot(transcript, changed, "b")
    transport = ScriptedTransport(transcript.incoming)

    with pytest.raises(
        LiveTraceTransportError,
        match="stopped snapshot copies differ",
    ):
        run_live_trace_transport(plan, transport, nonce=NONCE)

    assert _kinds(transport.writes) == [b"ABORT"]
    assert b"TRUSTED_CALL" not in b"".join(transport.writes)
    assert b"SINGLEBLOCK" not in b"".join(transport.writes)


def test_runtime_memory_drift_aborts_before_trusted_call(
    held,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    snapshot = clean_snapshot(plan)
    transcript = Transcript(plan)
    _ready(transcript, snapshot)
    _snapshot(transcript, snapshot, "a")
    _snapshot(transcript, snapshot, "b")
    transcript.send("READ", _uint(WRAPPER), _uint(len(CALL_BYTES)))
    transcript.receive("MEM", _uint(WRAPPER), _uint(len(CALL_BYTES)), b"x".hex())
    transport = ScriptedTransport(transcript.incoming)

    with pytest.raises(LiveTraceTransportError):
        run_live_trace_transport(plan, transport, nonce=NONCE)

    assert _kinds(transport.writes) == [b"READ", b"ABORT"]


def test_entry_drift_aborts_after_one_trusted_call_without_singleblock(
    held,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    snapshot = clean_snapshot(plan)
    transcript = _success_transcript(
        plan,
        snapshot,
        entry=entry_for(rip_after=TARGET + 1),
    )
    transport = ScriptedTransport(transcript.incoming)

    with pytest.raises(LiveTraceTransportError, match="trusted CALL"):
        run_live_trace_transport(plan, transport, nonce=NONCE)

    kinds = _kinds(transport.writes)
    assert kinds.count(b"TRUSTED_CALL") == 1
    assert b"SINGLEBLOCK" not in kinds
    assert kinds[-1] == b"ABORT"


def test_external_stop_aborts_after_exactly_one_singleblock_and_never_resumes(
    held,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    snapshot = clean_snapshot(plan)
    transcript = _success_transcript(
        plan,
        snapshot,
        stop=TraceStop(17, 0x500000, 0x8008, 0x9008),
    )
    transport = ScriptedTransport(transcript.incoming)

    with pytest.raises(LiveTraceTransportError, match="return target mismatch"):
        run_live_trace_transport(plan, transport, nonce=NONCE)

    kinds = _kinds(transport.writes)
    assert kinds.count(b"SINGLEBLOCK") == 1
    assert b"FINISH" not in kinds
    assert kinds[-1] == b"ABORT"


@pytest.mark.parametrize(
    ("mutate", "match"),
    (
        (
            lambda line: line.replace(b"\tv3c1\t", b"\tv2\t", 1),
            "version",
        ),
        (
            lambda line: line.replace(NONCE.encode(), b"A" * 32, 1),
            "nonce",
        ),
        (
            lambda line: line.replace(b"\t0000000000000000\t", b"\t0\t", 1),
            "sequence",
        ),
        (
            lambda line: line.replace(b"\t1\t", b"\t01\t", 1),
            "canonical",
        ),
    ),
)
def test_malformed_ready_header_or_uint_fails_before_resume(
    held,
    launcher: Path,
    mutate,
    match: str,
) -> None:
    plan = plan_for(held, launcher)
    snapshot = clean_snapshot(plan)
    transcript = Transcript(plan)
    _ready(transcript, snapshot)
    transcript.incoming[0] = mutate(transcript.incoming[0])
    transport = ScriptedTransport(transcript.incoming)

    with pytest.raises(LiveTraceTransportError, match=match):
        run_live_trace_transport(plan, transport, nonce=NONCE)

    assert b"TRUSTED_CALL" not in b"".join(transport.writes)
    assert b"SINGLEBLOCK" not in b"".join(transport.writes)
    assert len([line for line in transport.writes if line.startswith(b"ABORT\t")]) <= 1


def test_wrong_plan_digest_and_replayed_sequence_fail_closed(
    held,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    snapshot = clean_snapshot(plan)
    transcript = Transcript(plan)
    _ready(transcript, snapshot)
    transcript.incoming[0] = transcript.incoming[0].replace(
        plan.plan_sha256.encode(), b"f" * 64, 1
    )
    transport = ScriptedTransport(transcript.incoming)
    with pytest.raises(LiveTraceTransportError, match="plan digest"):
        run_live_trace_transport(plan, transport, nonce=NONCE)
    assert _kinds(transport.writes) == [b"ABORT"]

    transcript = _success_transcript(plan, snapshot)
    entry_index = next(
        index
        for index, line in enumerate(transcript.incoming)
        if line.startswith(b"ENTRY\t")
    )
    fields = transcript.incoming[entry_index].split(b"\t")
    fields[4] = b"0000000000000000"
    transcript.incoming[entry_index] = b"\t".join(fields)
    transport = ScriptedTransport(transcript.incoming)
    with pytest.raises(LiveTraceTransportError, match="sequence"):
        run_live_trace_transport(plan, transport, nonce=NONCE)
    assert _kinds(transport.writes).count(b"TRUSTED_CALL") == 1
    assert b"SINGLEBLOCK" not in _kinds(transport.writes)


def test_snapshot_row_order_and_text_hex_are_strict(
    held,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    snapshot = clean_snapshot(plan)
    transcript = Transcript(plan)
    _ready(transcript, snapshot)
    _snapshot(transcript, snapshot, "a")
    map_index = next(
        index
        for index, line in enumerate(transcript.incoming)
        if line.startswith(b"MAP\t")
    )
    transcript.incoming[map_index] = transcript.incoming[map_index].replace(
        b"\t0\t401000\t", b"\t1\t401000\t", 1
    )
    transport = ScriptedTransport(transcript.incoming)
    with pytest.raises(LiveTraceTransportError, match="index"):
        run_live_trace_transport(plan, transport, nonce=NONCE)
    assert _kinds(transport.writes) == [b"ABORT"]

    transcript = Transcript(plan)
    _ready(transcript, snapshot)
    _snapshot(transcript, snapshot, "a")
    begin_index = next(
        index
        for index, line in enumerate(transcript.incoming)
        if line.startswith(b"SNAP_BEGIN\t")
    )
    fields = transcript.incoming[begin_index].split(b"\t")
    fields[8] = b"ABC"
    transcript.incoming[begin_index] = b"\t".join(fields)
    transport = ScriptedTransport(transcript.incoming)
    with pytest.raises(LiveTraceTransportError, match="hex"):
        run_live_trace_transport(plan, transport, nonce=NONCE)


def test_oversized_or_non_ascii_frame_aborts_once(
    held,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    for line in (b"A" * 16385 + b"\n", b"READY\tv3\t\xff\n"):
        transport = ScriptedTransport([line])
        with pytest.raises(LiveTraceTransportError):
            run_live_trace_transport(plan, transport, nonce=NONCE)
        assert _kinds(transport.writes) == [b"ABORT"]


def test_stop_read_fault_and_singleblock_write_fault_never_retry_resume(
    held,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    snapshot = clean_snapshot(plan)
    transcript = _success_transcript(plan, snapshot)
    stop_read_number = next(
        index + 1
        for index, line in enumerate(transcript.incoming)
        if line.startswith(b"STOP\t")
    )
    transport = ScriptedTransport(
        transcript.incoming,
        read_error_at=stop_read_number,
    )
    with pytest.raises(LiveTraceTransportError, match="read failure"):
        run_live_trace_transport(plan, transport, nonce=NONCE)
    assert _kinds(transport.writes).count(b"SINGLEBLOCK") == 1
    assert _kinds(transport.writes)[-1] == b"ABORT"

    transcript = _success_transcript(plan, snapshot)
    transport = ScriptedTransport(
        transcript.incoming,
        write_error_kind=b"SINGLEBLOCK",
    )
    with pytest.raises(LiveTraceTransportError, match="write failure"):
        run_live_trace_transport(plan, transport, nonce=NONCE)
    assert _kinds(transport.writes).count(b"SINGLEBLOCK") == 1
    assert _kinds(transport.writes)[-1] == b"ABORT"


def test_abort_is_attempted_at_most_once_even_when_abort_write_fails(
    held,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    transport = ScriptedTransport(
        [b"malformed\n"],
        write_error_kind=b"ABORT",
    )

    with pytest.raises(LiveTraceTransportError):
        run_live_trace_transport(plan, transport, nonce=NONCE)

    assert _kinds(transport.writes) == [b"ABORT"]


def test_done_cleanup_flags_are_required_but_never_authorize_clear(
    held,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    snapshot = clean_snapshot(plan)
    transcript = _success_transcript(
        plan, snapshot, done=("1", "1", "1", "0")
    )
    transport = ScriptedTransport(transcript.incoming)

    with pytest.raises(LiveTraceTransportError, match="waitpid drain"):
        run_live_trace_transport(plan, transport, nonce=NONCE)

    kinds = _kinds(transport.writes)
    assert kinds.count(b"SINGLEBLOCK") == 1
    assert kinds.count(b"FINISH") == 1
    assert kinds[-1] == b"ABORT"


def test_deadline_and_configuration_caps_fail_closed(
    held,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    snapshot = clean_snapshot(plan)
    transcript = _success_transcript(plan, snapshot)
    moments = iter((10.0, 10.0, 16.0))
    transport = ScriptedTransport(transcript.incoming)
    with pytest.raises(LiveTraceTransportError, match="deadline"):
        run_live_trace_transport(
            plan,
            transport,
            nonce=NONCE,
            timeout_seconds=5.0,
            clock=lambda: next(moments),
        )
    assert _kinds(transport.writes) == [b"ABORT"]

    for nonce in ("f" * 31, "F" * 32, "g" * 32, None):
        with pytest.raises(ValueError, match="nonce"):
            run_live_trace_transport(
                plan,
                ScriptedTransport([]),
                nonce=nonce,
            )
    for timeout in (0, 61, True, float("inf")):
        with pytest.raises(ValueError, match="timeout"):
            run_live_trace_transport(
                plan,
                ScriptedTransport([]),
                nonce=NONCE,
                timeout_seconds=timeout,
            )
    with pytest.raises(ValueError, match="exactly bool"):
        run_live_trace_transport(
            plan,
            ScriptedTransport([]),
            nonce=NONCE,
            extended_diagnostic_timeout=1,
        )
    with pytest.raises(ValueError, match="loader RELRO.*exactly bool"):
        run_live_trace_transport(
            plan,
            ScriptedTransport([]),
            nonce=NONCE,
            loader_relro_hook_monitor=1,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="terminal-zero.*exactly bool"):
        run_live_trace_transport(
            plan,
            ScriptedTransport([]),
            nonce=NONCE,
            terminal_zero_callback_monitor=1,  # type: ignore[arg-type]
        )

    extended_transcript = _success_transcript(plan, snapshot)
    extended = run_live_trace_transport(
        plan,
        ScriptedTransport(extended_transcript.incoming),
        nonce=NONCE,
        timeout_seconds=600.0,
        extended_diagnostic_timeout=True,
    )
    assert extended.verdict.clear is True
    with pytest.raises(ValueError, match=r"\(0, 600\]"):
        run_live_trace_transport(
            plan,
            ScriptedTransport([]),
            nonce=NONCE,
            timeout_seconds=600.1,
            extended_diagnostic_timeout=True,
        )


@pytest.mark.parametrize(
    ("extended", "asan_writer", "expected"),
    (
        (False, False, 60.0),
        (True, False, 600.0),
        (False, True, 10800.0),
        (True, True, 10800.0),
    ),
)
def test_transport_timeout_cap_is_scoped_to_asan_writer_monitoring(
    extended: bool,
    asan_writer: bool,
    expected: float,
) -> None:
    assert live_transport._maximum_transport_timeout_seconds(
        extended_diagnostic_timeout=extended,
        asan_writer_monitoring=asan_writer,
    ) == expected


def test_transport_timeout_cap_rejects_type_confused_selectors() -> None:
    with pytest.raises(ValueError, match="exactly bool"):
        live_transport._maximum_transport_timeout_seconds(
            extended_diagnostic_timeout=False,
            asan_writer_monitoring=1,  # type: ignore[arg-type]
        )


def test_runtime_relocation_binder_requires_eager_decoder_lane_before_io(
    held,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)

    def binder(*_args: object) -> object:
        return object()

    with pytest.raises(ValueError, match="eager decoder lane"):
        run_live_trace_transport(
            plan,
            ScriptedTransport([]),
            nonce=NONCE,
            runtime_relocation_binder=binder,
        )

    with pytest.raises(
        ValueError,
        match="resolver candidates require one exact eager G6F source",
    ):
        run_live_trace_transport(
            plan,
            ScriptedTransport([]),
            nonce=NONCE,
            runtime_resolver_candidate_source=object(),
        )


def test_runtime_relocation_root_join_requires_exact_seal_identity() -> None:
    from tests.test_forward_edge_runtime_relocations import (
        _reader as relocation_reader,
        _runtime_inputs,
    )

    disposition, root_seal, memory = _runtime_inputs()
    read, _calls = relocation_reader(memory)
    state = live_transport._runtime_relocations_module.bind_runtime_relocation_state(
        disposition,
        root_seal,
        read,
        expected_disposition_sha256=disposition.digest(),
        expected_relocation_count=3,
        expected_reserved_pltgot_word_count=3,
        deadline_monotonic=time.monotonic() + 10.0,
    )
    _other_disposition, equal_but_separate_seal, _other_memory = _runtime_inputs()

    assert root_seal.digest() == equal_but_separate_seal.digest()
    assert live_transport._runtime_relocation_uses_exact_root_seal(
        state,
        root_seal,
    )
    assert not live_transport._runtime_relocation_uses_exact_root_seal(
        state,
        equal_but_separate_seal,
    )


def test_transport_result_preserves_legacy_positional_field_order() -> None:
    names = tuple(
        field.name
        for field in fields(live_transport.LiveTraceTransportResult)
    )
    collector_index = names.index("collector_max_steps")
    args = [object() for _ in range(5)]
    args.extend(None for _ in range(collector_index - len(args)))
    args.append(17)

    result = live_transport.LiveTraceTransportResult(*args)

    assert result.collector_max_steps == 17
    assert result.decoder_root_environment_seal is None
    assert result.runtime_resolver_candidate_inventory is None
    assert result.ordinary_plt_slot_census is None
    assert result.pre_root_interposition_inventory is None
    assert result.dynamic_plt_slot_plan_inventory is None
    assert result.dynamic_plt_live_bridge_result is None
    assert names[-6:] == (
        "decoder_root_environment_seal",
        "runtime_resolver_candidate_inventory",
        "ordinary_plt_slot_census",
        "dynamic_plt_slot_plan_inventory",
        "dynamic_plt_live_bridge_result",
        "pre_root_interposition_inventory",
    )


class _DynamicPltDriver:
    def __init__(self, *, mutation: str | None = None) -> None:
        self.mutation = mutation
        self.last: tuple[str, tuple[str, ...]] | None = None
        self.writes: list[tuple[str, tuple[str, ...], bool]] = []

    def read_memory(self, _address: int, _size: int) -> bytes:
        return DYNAMIC_PLT_INSTRUCTION

    def write(self, kind: str, *fields: str, resume: bool = False) -> None:
        self.last = (kind, fields)
        self.writes.append((kind, fields, resume))

    def read(self, kind: str, field_count: int) -> tuple[str, ...]:
        assert self.last is not None
        command, fields = self.last
        if kind == "DYNAMIC_PLT_PREPARED":
            assert command == "DYNAMIC_PLT_PREPARE"
            result = (
                fields[0], fields[1], fields[2], "4d", fields[3], fields[5],
                fields[6], "1000", "2000", "3000",
            )
        elif kind == "DYNAMIC_PLT_STOP":
            assert command == "DYNAMIC_PLT_SINGLESTEP"
            result = (
                fields[0], fields[1], fields[2], fields[3], "4d", fields[6],
                fields[5], fields[6], "1000", "2000", "3000",
            )
            if self.mutation == "target":
                result = (*result[:5], "203001", *result[6:])
            elif self.mutation == "slot":
                result = (*result[:7], "203001", *result[8:])
            elif self.mutation == "restore":
                result = (*result[:8], "1001", *result[9:])
        elif kind == "DYNAMIC_PLT_FINISHED":
            assert command == "DYNAMIC_PLT_FINISH"
            result = (
                fields[0], fields[1], fields[2], fields[3],
                "1000", "2000", "3000",
            )
        else:
            raise AssertionError(f"unexpected frame {kind}")
        assert len(result) == field_count
        return result


def test_dynamic_plt_host_bridge_binds_and_restores_every_jump(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inventory, _census = dynamic_plt_matching_inventory(monkeypatch)
    driver = _DynamicPltDriver()
    root = live_transport.LiveDecoderRootAnchor(
        77, 0x1000, 0x2000, 0x3000, 0, 0x4000, "a" * 64, "b" * 64
    )

    result = live_transport._drive_dynamic_plt_live_bridge(
        driver, inventory, root_anchor=root,
        decoder_seal=SimpleNamespace(seal_sha256="c" * 64), nonce=NONCE,
        live_instructions=(DYNAMIC_PLT_INSTRUCTION,),
    )

    assert result.transition_count == 1
    assert result.live_parent_transport_bound is True
    assert [row[0] for row in driver.writes] == [
        "DYNAMIC_PLT_PREPARE",
        "DYNAMIC_PLT_SINGLESTEP",
        "DYNAMIC_PLT_FINISH",
    ]
    assert driver.writes[1][2] is True
    assert all(row[2] is False for row in (driver.writes[0], driver.writes[2]))


@pytest.mark.parametrize("mutation", ("target", "slot", "restore"))
def test_dynamic_plt_host_bridge_rejects_hostile_parent_frame(
    monkeypatch: pytest.MonkeyPatch,
    mutation: str,
) -> None:
    inventory, _census = dynamic_plt_matching_inventory(monkeypatch)
    root = live_transport.LiveDecoderRootAnchor(
        77, 0x1000, 0x2000, 0x3000, 0, 0x4000, "a" * 64, "b" * 64
    )

    with pytest.raises((LiveTraceTransportError, RuntimeError)):
        live_transport._drive_dynamic_plt_live_bridge(
            _DynamicPltDriver(mutation=mutation), inventory, root_anchor=root,
            decoder_seal=SimpleNamespace(seal_sha256="c" * 64), nonce=NONCE,
            live_instructions=(DYNAMIC_PLT_INSTRUCTION,),
        )


def test_v5d8f_rejects_trace_all_launcher_cross_splice() -> None:
    inputs = live_transport.ZeroSyscallSessionInputs(
        trace_all_launcher_sha256="a" * 64,
        pre_root_policy_sha256="b" * 64,
        pre_root_policy_match_sha256="c" * 64,
        calibration_zero_observation_sha256="d" * 64,
    )

    with pytest.raises(ValueError, match="trace-all launcher digest differs"):
        inputs.attest_trace_all_launcher("e" * 64)
    inputs.attest_trace_all_launcher("a" * 64)


def _decoder_wire_frame(
    plan_sha256: str,
    sequence: int,
    kind: str,
    *fields: str,
    version: str = "v5d1",
) -> bytes:
    return (
        "\t".join(
            (
                kind,
                version,
                NONCE,
                plan_sha256,
                f"{sequence:016x}",
                *fields,
            )
        )
        + "\n"
    ).encode("ascii")


def _decoder_startup_parser_fixture(
    monkeypatch: pytest.MonkeyPatch,
    held: object,
    launcher: Path,
    *,
    root_rule_allowed: bool = True,
    main_mutation: str | None = None,
):
    _pin_collected_live_decoder_module(monkeypatch)
    plan = phase1d5_plan(plan_for(held, launcher))
    startup, main = _startup_evidence_for(plan)
    ordered = plan.ordered_startup_policy
    main_site = object()
    main_target = object()
    main_call_digest = "7" * 64

    class DecoderPolicy:
        def __init__(self) -> None:
            self.libc_main_call_site = main_site
            self.main_target = main_target
            self.decoder_spans = (
                SimpleNamespace(
                    location=main_site,
                    raw_sha256=main_call_digest,
                ),
            )

        def canonical_bytes(self, _deadline_monotonic: float | None = None) -> bytes:
            return b"policy"

    class DecoderSeal:
        def canonical_bytes(self, _deadline_monotonic: float | None = None) -> bytes:
            return b"seal"

        def absolute(self, location: object) -> int:
            if location is main_site:
                return startup.libc_load_bias + ordered.main_call_offset
            if location is main_target:
                return ordered.caller_rip
            raise AssertionError("unexpected decoder location")

        def allows_indirect_target(self, site: int, target: int) -> bool:
            root_edge = (
                site == startup.rip_before and target == startup.rip_after
            )
            main_edge = (
                site == startup.libc_load_bias + ordered.main_call_offset
                and target == ordered.caller_rip
            )
            return (root_rule_allowed and root_edge) or main_edge

    monkeypatch.setattr(live_decoder, "LiveDecoderPolicy", DecoderPolicy)
    monkeypatch.setattr(live_decoder, "LiveDecoderSeal", DecoderSeal)
    policy = DecoderPolicy()
    seal = DecoderSeal()
    main_call = [
        _uint(startup.tid),
        _uint(startup.libc_load_bias + ordered.main_call_offset),
        _uint(main.rip),
        _uint(main.rsp + 8),
        _uint(main.rsp),
        _uint(main.ssp + 8),
        _uint(main.ssp),
        _uint(main.stack_return_rip),
        _uint(main.shadow_main_return_rip),
        main_call_digest,
    ]
    if main_mutation == "global_union_target":
        main_call[2] = _uint(startup.rip_after)
    elif main_mutation == "wrong_digest":
        main_call[9] = "8" * 64
    elif main_mutation == "wrong_stack_return":
        main_call[7] = _uint(main.stack_return_rip + 1)
    elif main_mutation is not None:
        raise AssertionError("unknown main-call mutation")
    incoming = [
        _decoder_wire_frame(
            plan.plan_sha256, 0, "STARTUP_CALL", *_startup_fields(startup)
        ),
        _decoder_wire_frame(
            plan.plan_sha256, 1, "LIBC_MAIN_CALL", *main_call
        ),
        _decoder_wire_frame(
            plan.plan_sha256,
            2,
            "MAIN_ENTRY",
            *_main_entry_fields(main, ordered.policy_sha256),
        ),
    ]
    driver = live_transport._Driver(
        ScriptedTransport(incoming),
        nonce=NONCE,
        plan_sha256=plan.plan_sha256,
        version="v5d1",
        deadline=10.0,
        clock=lambda: 0.0,
    )
    return driver, plan, policy, seal, startup, main


def test_v5d1_parses_both_indirect_sites_against_distinct_rules(
    monkeypatch: pytest.MonkeyPatch,
    held: object,
    launcher: Path,
) -> None:
    driver, plan, policy, seal, startup, main = (
        _decoder_startup_parser_fixture(monkeypatch, held, launcher)
    )

    observed = live_transport._parse_ordered_startup_transitions(
        driver,
        plan=plan,
        expected_pid=startup.tid,
        decoder_policy=policy,
        decoder_seal=seal,
    )

    assert observed[:2] == (startup, main)
    assert observed[2] is not None
    assert observed[2].rip_before != startup.rip_before
    assert observed[2].rip_after == main.rip


def test_candidate_site_rule_expands_from_terminator_to_block_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _pin_collected_live_decoder_module(monkeypatch)
    site = object()
    target = object()

    class DecoderPolicy:
        candidate_graph_complete = True
        candidate_indirect_targets_bound = True
        candidate_manifest_sha256 = "a" * 64
        indirect_site_rules = (
            SimpleNamespace(
                authority_kind="independent_candidate",
                site=site,
                terminator="jump_indirect",
                allowed_targets=(target,),
            ),
        )

        def canonical_bytes(self, _deadline: float) -> bytes:
            return b"policy"

    class DecoderSeal:
        def canonical_bytes(self, _deadline: float) -> bytes:
            return b"seal"

        def absolute(self, location: object) -> int:
            return 0x103 if location is site else 0x200

    monkeypatch.setattr(live_decoder, "LiveDecoderPolicy", DecoderPolicy)
    monkeypatch.setattr(live_decoder, "LiveDecoderSeal", DecoderSeal)
    blocks = (
        TraceBlock(
            0x100,
            0x105,
            "jump_indirect",
            None,
            None,
            0,
            2,
            "1" * 64,
        ),
        TraceBlock(0x200, 0x201, "ret", None, None, 8, 1, "2" * 64),
    )

    rows = live_transport._candidate_block_site_targets(
        SimpleNamespace(blocks=blocks, manifest_sha256="a" * 64),
        DecoderPolicy(),
        DecoderSeal(),
        live_transport.time.monotonic() + 1.0,
    )

    assert rows == ((0x100, (0x200,)),)


def test_candidate_site_rule_must_match_one_indirect_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _pin_collected_live_decoder_module(monkeypatch)
    site = object()
    target = object()

    class DecoderPolicy:
        candidate_graph_complete = True
        candidate_indirect_targets_bound = True
        candidate_manifest_sha256 = "a" * 64
        indirect_site_rules = (
            SimpleNamespace(
                authority_kind="independent_candidate",
                site=site,
                terminator="jump_indirect",
                allowed_targets=(target,),
            ),
        )

        def canonical_bytes(self, _deadline: float) -> bytes:
            return b"policy"

    class DecoderSeal:
        def canonical_bytes(self, _deadline: float) -> bytes:
            return b"seal"

        def absolute(self, location: object) -> int:
            return 0x180 if location is site else 0x200

    monkeypatch.setattr(live_decoder, "LiveDecoderPolicy", DecoderPolicy)
    monkeypatch.setattr(live_decoder, "LiveDecoderSeal", DecoderSeal)
    blocks = (
        TraceBlock(
            0x100,
            0x105,
            "jump_indirect",
            None,
            None,
            0,
            2,
            "1" * 64,
        ),
        TraceBlock(0x200, 0x201, "ret", None, None, 8, 1, "2" * 64),
    )

    with pytest.raises(LiveTraceTransportError, match="lacks one exact"):
        live_transport._candidate_block_site_targets(
            SimpleNamespace(blocks=blocks, manifest_sha256="a" * 64),
            DecoderPolicy(),
            DecoderSeal(),
            live_transport.time.monotonic() + 1.0,
        )


def test_candidate_site_policy_must_bind_the_same_plan_manifest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _pin_collected_live_decoder_module(monkeypatch)

    class DecoderPolicy:
        candidate_graph_complete = True
        candidate_indirect_targets_bound = True
        candidate_manifest_sha256 = "a" * 64
        indirect_site_rules = ()

        def canonical_bytes(self, _deadline: float) -> bytes:
            return b"policy"

    class DecoderSeal:
        def canonical_bytes(self, _deadline: float) -> bytes:
            return b"seal"

    monkeypatch.setattr(live_decoder, "LiveDecoderPolicy", DecoderPolicy)
    monkeypatch.setattr(live_decoder, "LiveDecoderSeal", DecoderSeal)

    with pytest.raises(LiveTraceTransportError, match="graph is not bound"):
        live_transport._candidate_block_site_targets(
            SimpleNamespace(blocks=(), manifest_sha256="b" * 64),
            DecoderPolicy(),
            DecoderSeal(),
            live_transport.time.monotonic() + 1.0,
        )


@pytest.mark.parametrize(
    "mutation",
    ("global_union_target", "wrong_digest", "wrong_stack_return"),
)
def test_v5d1_rejects_wrong_libc_site_evidence_before_main_anchor(
    monkeypatch: pytest.MonkeyPatch,
    held: object,
    launcher: Path,
    mutation: str,
) -> None:
    driver, plan, policy, seal, startup, _main = (
        _decoder_startup_parser_fixture(
            monkeypatch,
            held,
            launcher,
            main_mutation=mutation,
        )
    )

    with pytest.raises(
        LiveTraceTransportError,
        match="libc main call differs from its decoder site rule",
    ):
        live_transport._parse_ordered_startup_transitions(
            driver,
            plan=plan,
            expected_pid=startup.tid,
            decoder_policy=policy,
            decoder_seal=seal,
        )


def test_v5d1_rejects_root_edge_missing_from_its_own_rule(
    monkeypatch: pytest.MonkeyPatch,
    held: object,
    launcher: Path,
) -> None:
    driver, plan, policy, seal, startup, _main = (
        _decoder_startup_parser_fixture(
            monkeypatch,
            held,
            launcher,
            root_rule_allowed=False,
        )
    )

    with pytest.raises(
        LiveTraceTransportError,
        match="root startup transition is absent from its decoder site rule",
    ):
        live_transport._parse_ordered_startup_transitions(
            driver,
            plan=plan,
            expected_pid=startup.tid,
            decoder_policy=policy,
            decoder_seal=seal,
        )


def test_v5d1_decoder_bind_is_one_shot_and_precedes_startup_resume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _pin_collected_live_decoder_module(monkeypatch)
    policy = decoder_policy_fixture()
    _manifest, object_seal = decoder_runtime_evidence()
    expected_seal = bind_live_decoder_runtime(policy, object_seal)
    plan_sha256 = "d" * 64
    incoming = [
        _decoder_wire_frame(
            plan_sha256,
            1,
            "DECODER_BOUND",
            policy.policy_sha256,
            object_seal.digest(),
            expected_seal.seal_sha256,
        ),
        _decoder_wire_frame(
            plan_sha256,
            3,
            "DONE",
            "1",
            "1",
            "1",
            "1",
            expected_seal.seal_sha256,
        ),
    ]
    transport = ScriptedTransport(incoming)
    driver = live_transport._Driver(
        transport,
        nonce=NONCE,
        plan_sha256=plan_sha256,
        version="v5d1",
        deadline=10.0,
        clock=lambda: 0.0,
    )
    seen: list[tuple[tuple[bytes, ...], RuntimeObjectSeal, float]] = []

    def decoder(
        values: tuple[bytes, ...],
        seal: RuntimeObjectSeal,
        deadline_monotonic: float,
    ) -> object:
        seen.append((values, seal, deadline_monotonic))
        return bind_live_decoder_runtime(
            policy,
            seal,
            deadline_monotonic=deadline_monotonic,
        )

    result = live_transport._bind_decoder_session(
        driver,
        decoder_policy=policy,
        decoder=decoder,
        object_bytes=(DECODER_ROOT_BYTES, DECODER_LIBC_BYTES),
        root_object_seal=object_seal,
    )

    assert result is not None
    assert result.seal_sha256 == expected_seal.seal_sha256
    assert len(seen) == 1
    assert seen[0][:2] == (
        (DECODER_ROOT_BYTES, DECODER_LIBC_BYTES),
        object_seal,
    )
    assert seen[0][2] > live_transport.time.monotonic()
    driver.write("STARTUP_GO", result.seal_sha256, resume=True)
    assert _kinds(transport.writes) == [b"BIND_DECODER", b"STARTUP_GO"]
    assert driver.resume_commands == 1
    binding = transport.writes[0].decode("ascii").rstrip().split("\t")
    assert binding[5:] == [
        policy.policy_sha256,
        object_seal.digest(),
        expected_seal.seal_sha256,
    ]
    cleanup = live_transport._require_done(
        driver,
        decoder_seal_sha256=expected_seal.seal_sha256,
    )
    assert cleanup == LiveTraceCleanupEvidence(True, True, True, True)


def test_v5d1_decoder_bind_carries_complete_runtime_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _pin_collected_live_decoder_module(monkeypatch)
    policy = complete_decoder_policy_fixture()
    _manifest, object_seal = decoder_runtime_evidence(
        root_bytes=DECODER_CLOSED_ROOT_BYTES,
        libc_bytes=DECODER_CLOSED_LIBC_BYTES,
    )
    expected_seal = bind_live_decoder_runtime(policy, object_seal)
    plan_sha256 = "d" * 64
    transport = ScriptedTransport([
        _decoder_wire_frame(
            plan_sha256,
            1,
            "DECODER_BOUND",
            policy.policy_sha256,
            object_seal.digest(),
            expected_seal.seal_sha256,
        ),
    ])
    driver = live_transport._Driver(
        transport,
        nonce=NONCE,
        plan_sha256=plan_sha256,
        version="v5d1",
        deadline=10.0,
        clock=lambda: 0.0,
    )

    result = live_transport._bind_decoder_session(
        driver,
        decoder_policy=policy,
        decoder=lambda _values, seal, deadline_monotonic: (
            bind_live_decoder_runtime(
                policy,
                seal,
                deadline_monotonic=deadline_monotonic,
            )
        ),
        object_bytes=(
            DECODER_CLOSED_ROOT_BYTES,
            DECODER_CLOSED_LIBC_BYTES,
        ),
        root_object_seal=object_seal,
    )

    assert result.complete_decoder_graph is True
    assert result.runtime_complete_graph_bound is True
    assert result.runtime_graph_instruction_count == 8
    assert result.runtime_graph_sha256 == expected_seal.runtime_graph_sha256
    assert _kinds(transport.writes) == [b"BIND_DECODER"]
    assert driver.resume_commands == 0


def test_v5d8b_mints_d8_from_exact_complete_runtime_seal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _pin_collected_live_decoder_module(monkeypatch)
    _pin_collected_collector_modules(monkeypatch)
    runtime_index_fixture = collector_runtime_index_fixture()

    result = live_transport._mint_collector_snapshot(
        runtime_index_fixture._source_seal,
        COLLECTOR_ORDERED,
        live_transport.time.monotonic() + 2.0,
    )

    assert type(result) is collector_session.CollectorSessionSnapshot
    assert result.snapshot_sha256 == collector_snapshot_fixture().snapshot_sha256
    assert result.decoder_seal_sha256 == (
        runtime_index_fixture.decoder_seal_sha256
    )
    assert result.live_collector_provenance_bound is False
    assert result.gap_free_history is False
    assert result.verifier_authority is False


def _collector_root_step_fixture(
    monkeypatch: pytest.MonkeyPatch,
    *,
    stop_snapshot_sha256: str | None = None,
    stop_rip_delta: int = 0,
) -> tuple[
    live_transport._Driver,
    ScriptedTransport,
    object,
    live_transport.LiveDecoderRootAnchor,
    object,
    str,
]:
    _pin_collected_collector_modules(monkeypatch)
    sealed = collector_snapshot_fixture()
    anchor = live_transport.LiveDecoderRootAnchor(
        sealed.snapshot_pid,
        COLLECTOR_ORDERED.root_entry_rip,
        0x9007,
        0xA000,
        0,
        COLLECTOR_LIBC_BIAS,
        COLLECTOR_ORDERED.root_block_sha256,
        COLLECTOR_ORDERED.policy_sha256,
    )
    reference = collector_trace.begin_collector_trace(
        sealed,
        collector_trace.CollectorStopState(
            anchor.tid,
            anchor.rip,
            anchor.rsp,
            anchor.ssp,
        ),
    )
    ticket = reference.prepare_resume(
        COLLECTOR_ORDERED.root_block_bytes,
        lambda _address: 0,
    )
    after = collector_trace.CollectorStopState(
        anchor.tid,
        COLLECTOR_LIBC_BIAS + COLLECTOR_LIBC_START.virtual_address
        + stop_rip_delta,
        ticket.expected_rsp,
        ticket.expected_ssp,
    )
    return_word = COLLECTOR_ORDERED.root_return_rip.to_bytes(8, "little")
    plan_sha256 = "d" * 64
    incoming = [
        _decoder_wire_frame(
            plan_sha256,
            1,
            "MEM",
            _uint(COLLECTOR_ORDERED.root_entry_rip),
            _uint(len(COLLECTOR_ORDERED.root_block_bytes)),
            COLLECTOR_ORDERED.root_block_bytes.hex(),
            version="v5d8b",
        ),
        _decoder_wire_frame(
            plan_sha256,
            3,
            "COLLECTOR_STOP",
            stop_snapshot_sha256 or sealed.snapshot_sha256,
            ticket.ticket_sha256,
            _uint(after.tid),
            _uint(after.rip),
            _uint(after.rsp),
            _uint(after.ssp),
            version="v5d8b",
        ),
    ]
    if stop_rip_delta == 0 and stop_snapshot_sha256 is None:
        incoming.extend((
            _decoder_wire_frame(
                plan_sha256,
                5,
                "MEM",
                _uint(after.rsp),
                "8",
                return_word.hex(),
                version="v5d8b",
            ),
            _decoder_wire_frame(
                plan_sha256,
                7,
                "MEM",
                _uint(after.ssp),
                "8",
                return_word.hex(),
                version="v5d8b",
            ),
        ))
    transport = ScriptedTransport(incoming)
    driver = live_transport._Driver(
        transport,
        nonce=NONCE,
        plan_sha256=plan_sha256,
        version="v5d8b",
        deadline=10.0,
        clock=lambda: 0.0,
    )
    if stop_rip_delta == 0 and stop_snapshot_sha256 is None:
        reference_transition = reference.complete_stop(
            ticket,
            after,
            lambda _address: COLLECTOR_ORDERED.root_return_rip,
        )
        expected_transcript = reference.transcript_sha256
    else:
        reference_transition = None
        expected_transcript = ""
    return (
        driver,
        transport,
        sealed,
        anchor,
        reference_transition,
        expected_transcript,
    )


def test_v5d8b_drives_one_live_root_step_through_d8a(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (
        driver,
        transport,
        sealed,
        anchor,
        reference_transition,
        expected_transcript,
    ) = _collector_root_step_fixture(monkeypatch)

    transition, transcript_sha256 = live_transport._drive_collector_root_step(
        driver,
        collector_snapshot=sealed,
        root_anchor=anchor,
    )

    assert transition == reference_transition
    assert transcript_sha256 == expected_transcript
    assert _kinds(transport.writes) == [
        b"READ",
        b"COLLECTOR_ROOT_STEP",
        b"READ",
        b"READ",
        b"STARTUP_GO",
    ]
    assert driver.resume_commands == 2
    assert not transport.incoming


@pytest.mark.parametrize("attack", ("snapshot_echo", "post_stop"))
def test_v5d8b_rejects_hostile_root_stop_before_startup_resume(
    monkeypatch: pytest.MonkeyPatch,
    attack: str,
) -> None:
    kwargs = (
        {"stop_snapshot_sha256": "f" * 64}
        if attack == "snapshot_echo"
        else {"stop_rip_delta": 1}
    )
    driver, transport, sealed, anchor, _transition, _digest = (
        _collector_root_step_fixture(monkeypatch, **kwargs)
    )

    with pytest.raises(
        LiveTraceTransportError,
        match=("echo differs" if attack == "snapshot_echo" else "failed"),
    ):
        live_transport._drive_collector_root_step(
            driver,
            collector_snapshot=sealed,
            root_anchor=anchor,
        )

    assert _kinds(transport.writes) == [b"READ", b"COLLECTOR_ROOT_STEP"]
    assert driver.resume_commands == 1


def _collector_startup_path_fixture(
    monkeypatch: pytest.MonkeyPatch,
    *,
    final_rip_delta: int = 0,
    version: str = "v5d8c",
    session_binding_sha256: str | None = None,
    stop_binding_sha256: str | None = None,
) -> tuple[
    live_transport._Driver,
    ScriptedTransport,
    object,
    live_transport.LiveDecoderRootAnchor,
    tuple[object, ...],
    str,
]:
    _pin_collected_collector_modules(monkeypatch)
    sealed = collector_snapshot_fixture()
    anchor = live_transport.LiveDecoderRootAnchor(
        sealed.snapshot_pid,
        COLLECTOR_ORDERED.root_entry_rip,
        0x9007,
        0xA000,
        0,
        COLLECTOR_LIBC_BIAS,
        COLLECTOR_ORDERED.root_block_sha256,
        COLLECTOR_ORDERED.policy_sha256,
    )
    initial = collector_trace.CollectorStopState(
        anchor.tid,
        anchor.rip,
        anchor.rsp,
        anchor.ssp,
    )
    reference = (
        collector_trace.begin_collector_trace(
            sealed,
            initial,
            session_binding_sha256=session_binding_sha256,
        )
        if session_binding_sha256 is not None
        else collector_trace.begin_collector_trace(sealed, initial)
    )
    root_ticket = reference.prepare_resume(
        COLLECTOR_ORDERED.root_block_bytes,
        lambda _address: 0,
    )
    libc_start_rip = COLLECTOR_LIBC_BIAS + COLLECTOR_LIBC_START.virtual_address
    root_after = collector_trace.CollectorStopState(
        anchor.tid,
        libc_start_rip,
        root_ticket.expected_rsp,
        root_ticket.expected_ssp,
    )
    root_return = COLLECTOR_ORDERED.root_return_rip
    root_transition = reference.complete_stop(
        root_ticket,
        root_after,
        lambda _address: root_return,
    )
    libc_block = sealed.block_at(libc_start_rip)
    assert libc_block is not None
    libc_bytes = b"\x90\xc3"
    libc_ticket = reference.prepare_resume(
        libc_bytes,
        lambda _address: root_return,
    )
    final = collector_trace.CollectorStopState(
        anchor.tid,
        root_return + final_rip_delta,
        libc_ticket.expected_rsp,
        libc_ticket.expected_ssp,
    )
    plan_sha256 = "d" * 64
    return_word = root_return.to_bytes(8, "little")
    incoming = [
        _decoder_wire_frame(
            plan_sha256, 1, "MEM",
            _uint(COLLECTOR_ORDERED.root_entry_rip),
            _uint(len(COLLECTOR_ORDERED.root_block_bytes)),
            COLLECTOR_ORDERED.root_block_bytes.hex(),
            version=version,
        ),
        _decoder_wire_frame(
            plan_sha256, 3, "COLLECTOR_STOP",
            sealed.snapshot_sha256, root_ticket.ticket_sha256,
            _uint(root_after.tid), _uint(root_after.rip),
            _uint(root_after.rsp), _uint(root_after.ssp),
            *(
                (
                    stop_binding_sha256
                    if stop_binding_sha256 is not None
                    else session_binding_sha256,
                )
                if session_binding_sha256 is not None
                else ()
            ),
            version=version,
        ),
        _decoder_wire_frame(
            plan_sha256, 5, "MEM", _uint(root_after.rsp), "8",
            return_word.hex(), version=version,
        ),
        _decoder_wire_frame(
            plan_sha256, 7, "MEM", _uint(root_after.ssp), "8",
            return_word.hex(), version=version,
        ),
        _decoder_wire_frame(
            plan_sha256, 9, "MEM", _uint(libc_block.start_rip),
            _uint(len(libc_bytes)), libc_bytes.hex(), version=version,
        ),
        _decoder_wire_frame(
            plan_sha256, 11, "MEM", _uint(root_after.rsp), "8",
            return_word.hex(), version=version,
        ),
        _decoder_wire_frame(
            plan_sha256, 13, "MEM", _uint(root_after.ssp), "8",
            return_word.hex(), version=version,
        ),
        _decoder_wire_frame(
            plan_sha256, 15, "COLLECTOR_STOP",
            sealed.snapshot_sha256, libc_ticket.ticket_sha256,
            _uint(final.tid), _uint(final.rip),
            _uint(final.rsp), _uint(final.ssp),
            *(
                (
                    stop_binding_sha256
                    if stop_binding_sha256 is not None
                    else session_binding_sha256,
                )
                if session_binding_sha256 is not None
                else ()
            ),
            version=version,
        ),
    ]
    transport = ScriptedTransport(incoming)
    driver = live_transport._Driver(
        transport,
        nonce=NONCE,
        plan_sha256=plan_sha256,
        version=version,
        deadline=10.0,
        clock=lambda: 0.0,
    )
    if final_rip_delta == 0:
        libc_transition = reference.complete_stop(
            libc_ticket,
            final,
            lambda _address: 0,
        )
        expected = (root_transition, libc_transition)
        transcript = reference.transcript_sha256
    else:
        expected = ()
        transcript = ""
    return driver, transport, sealed, anchor, expected, transcript


def test_v5d8c_tickets_each_startup_block_until_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    driver, transport, sealed, anchor, expected, transcript = (
        _collector_startup_path_fixture(monkeypatch)
    )

    transitions, replay_rows, observed_transcript = (
        live_transport._drive_collector_startup_path(
            driver,
            collector_snapshot=sealed,
            root_anchor=anchor,
            main_target_rip=COLLECTOR_ORDERED.root_return_rip,
        )
    )

    assert transitions == expected
    assert observed_transcript == transcript
    assert len(replay_rows) == 2
    assert replay_rows[0].live_bytes == COLLECTOR_ORDERED.root_block_bytes
    assert replay_rows[1].live_bytes == b"\x90\xc3"
    assert len(replay_rows[0].word_reads) == 2
    assert len(replay_rows[1].word_reads) == 2
    assert _kinds(transport.writes) == [
        b"READ", b"COLLECTOR_ROOT_STEP", b"READ", b"READ",
        b"READ", b"READ", b"READ", b"COLLECTOR_STEP", b"STARTUP_GO",
    ]
    assert driver.resume_commands == 3
    assert not transport.incoming


def test_v5d8c_explicit_collector_limit_rejects_before_second_resume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    driver, transport, sealed, anchor, _expected, _transcript = (
        _collector_startup_path_fixture(monkeypatch)
    )

    with pytest.raises(LiveTraceTransportError, match="exceeds its step cap"):
        live_transport._drive_collector_startup_path(
            driver,
            collector_snapshot=sealed,
            root_anchor=anchor,
            main_target_rip=COLLECTOR_ORDERED.root_return_rip,
            max_steps=1,
        )

    assert driver.resume_commands == 1
    assert b"COLLECTOR_STEP" not in _kinds(transport.writes)
    assert b"STARTUP_GO" not in _kinds(transport.writes)


@pytest.mark.parametrize("max_steps", (True, 0, 100_001))
def test_v5d8c_rejects_malformed_collector_limit_before_io(
    monkeypatch: pytest.MonkeyPatch,
    max_steps: object,
) -> None:
    driver, transport, sealed, anchor, _expected, _transcript = (
        _collector_startup_path_fixture(monkeypatch)
    )

    with pytest.raises(LiveTraceTransportError, match="step limit"):
        live_transport._drive_collector_startup_path(
            driver,
            collector_snapshot=sealed,
            root_anchor=anchor,
            main_target_rip=COLLECTOR_ORDERED.root_return_rip,
            max_steps=max_steps,  # type: ignore[arg-type]
        )

    assert driver.resume_commands == 0
    assert not transport.writes


def test_v5d8c_rejects_hostile_intermediate_stop_before_startup_resume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    driver, transport, sealed, anchor, _expected, _transcript = (
        _collector_startup_path_fixture(monkeypatch, final_rip_delta=1)
    )

    with pytest.raises(LiveTraceTransportError, match="startup path failed"):
        live_transport._drive_collector_startup_path(
            driver,
            collector_snapshot=sealed,
            root_anchor=anchor,
            main_target_rip=COLLECTOR_ORDERED.root_return_rip,
        )

    assert _kinds(transport.writes)[-1] == b"COLLECTOR_STEP"
    assert b"STARTUP_GO" not in _kinds(transport.writes)


def test_v5d8d_tickets_from_intermediate_main_to_terminal_caller(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    driver, transport, sealed, anchor, expected, transcript = (
        _collector_startup_path_fixture(monkeypatch, version="v5d8d")
    )

    transitions, replay_rows, observed_transcript = (
        live_transport._drive_collector_startup_path(
            driver,
            collector_snapshot=sealed,
            root_anchor=anchor,
            main_target_rip=(
                COLLECTOR_LIBC_BIAS
                + COLLECTOR_LIBC_START.virtual_address
            ),
            terminal_target_rip=COLLECTOR_ORDERED.root_return_rip,
        )
    )

    assert transitions == expected
    assert observed_transcript == transcript
    assert len(replay_rows) == 2
    assert _kinds(transport.writes)[-1] == b"STARTUP_GO"
    assert driver.resume_commands == 3
    assert not transport.incoming


def test_v5d8f_binds_every_resume_and_stop_before_protected_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    binding = "e" * 64
    driver, transport, sealed, anchor, expected, transcript = (
        _collector_startup_path_fixture(
            monkeypatch,
            version="v5d8f",
            session_binding_sha256=binding,
        )
    )

    transitions, replay_rows, observed_transcript = (
        live_transport._drive_collector_startup_path(
            driver,
            collector_snapshot=sealed,
            root_anchor=anchor,
            main_target_rip=(
                COLLECTOR_LIBC_BIAS
                + COLLECTOR_LIBC_START.virtual_address
            ),
            terminal_target_rip=COLLECTOR_ORDERED.root_return_rip,
            session_binding_sha256=binding,
        )
    )

    assert transitions == expected
    assert observed_transcript == transcript
    assert all(
        (row.stop_kind, row.stop_signal, row.siginfo_code)
        == ("singleblock", 5, 2)
        for row in replay_rows
    )
    bound_writes = [
        frame
        for frame in transport.writes
        if frame.split(b"\t", 1)[0]
        in {b"COLLECTOR_ROOT_STEP", b"COLLECTOR_STEP", b"STARTUP_GO"}
    ]
    assert len(bound_writes) == 3
    assert all(frame.rstrip(b"\n").split(b"\t")[-1] == binding.encode()
               for frame in bound_writes)
    assert driver.resume_commands == 3
    assert not transport.incoming


def test_v5d8f_rejects_wrong_stop_binding_before_next_resume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    binding = "e" * 64
    driver, transport, sealed, anchor, _expected, _transcript = (
        _collector_startup_path_fixture(
            monkeypatch,
            version="v5d8f",
            session_binding_sha256=binding,
            stop_binding_sha256="f" * 64,
        )
    )

    with pytest.raises(LiveTraceTransportError, match="binding echo differs"):
        live_transport._drive_collector_startup_path(
            driver,
            collector_snapshot=sealed,
            root_anchor=anchor,
            main_target_rip=COLLECTOR_ORDERED.root_return_rip,
            session_binding_sha256=binding,
        )

    assert _kinds(transport.writes) == [b"READ", b"COLLECTOR_ROOT_STEP"]
    assert driver.resume_commands == 1


def test_v5d8f_inputs_bind_exact_trace_all_launcher() -> None:
    inputs = live_transport.ZeroSyscallSessionInputs(
        trace_all_launcher_sha256="a" * 64,
        pre_root_policy_sha256="b" * 64,
        pre_root_policy_match_sha256="c" * 64,
        calibration_zero_observation_sha256="d" * 64,
    )

    assert inputs.trace_all_launcher_sha256 == "a" * 64
    with pytest.raises(ValueError, match="lowercase SHA-256"):
        live_transport.ZeroSyscallSessionInputs(
            trace_all_launcher_sha256="A" * 64,
            pre_root_policy_sha256="b" * 64,
            pre_root_policy_match_sha256="c" * 64,
            calibration_zero_observation_sha256="d" * 64,
        )


def test_v5d8f_parent_identity_rejects_tracee_alias() -> None:
    plan_sha256 = "d" * 64
    incoming = [
        _decoder_wire_frame(
            plan_sha256,
            0,
            "PARENT_ID",
            _uint(73),
            _uint(99),
            version="v5d8f",
        )
    ]
    driver = live_transport._Driver(
        ScriptedTransport(incoming),
        nonce=NONCE,
        plan_sha256=plan_sha256,
        version="v5d8f",
        deadline=10.0,
        clock=lambda: 0.0,
    )

    with pytest.raises(LiveTraceTransportError, match="identities overlap"):
        live_transport._parse_zero_session_parent_identity(
            driver,
            tracee_pid=73,
        )


def _current_run_pre_root_fixture(*, mutate_ordinal: int | None = None):
    from src.verification.forward_edge_live_object_policy import (
        make_phase1d4_safe_fixture_live_object_policy,
    )
    from src.verification.forward_edge_ordered_startup import (
        make_phase1d5_safe_fixture_ordered_startup_policy,
    )
    policy = load_phase1d5_pre_root_syscall_policy()
    object_policy = make_phase1d4_safe_fixture_live_object_policy()
    ordered = make_phase1d5_safe_fixture_ordered_startup_policy()
    plan_sha256 = "d" * 64
    plan = SimpleNamespace(
        live_object_policy=object_policy,
        ordered_startup_policy=ordered,
        elf_sha256=policy.metadata["elf_sha256"],
        launcher_sha256=policy.metadata["trace_all_launcher_sha256"],
        target_entry_rip=policy.metadata["protected_start_rip"],
        plan_sha256=plan_sha256,
    )
    held_objects = []
    maps = []
    biases: dict[int, int] = {}
    for object_index, item in enumerate(object_policy.manifest.objects):
        bias = 0 if item.elf_type == "ET_EXEC" else (object_index + 1) << 36
        biases[object_index] = bias
        device = "08:01"
        inode = 1000 + object_index
        held_objects.append(SimpleNamespace(
            object_index=object_index,
            canonical_path=item.canonical_path,
            sha256=item.sha256,
            size=item.size,
            device=device,
            inode=inode,
        ))
        for segment in item.executable_segments:
            maps.append(SimpleNamespace(
                start=bias + segment.virtual_address,
                end=bias + segment.virtual_address + segment.memory_size,
                file_offset=segment.file_offset,
                device=device,
                inode=inode,
                path=item.canonical_path,
            ))
    seal = SimpleNamespace(
        held_objects=tuple(held_objects),
        maps=tuple(maps),
        canonical_bytes=lambda: b"sealed-current-run-objects",
        digest=lambda: "e" * 64,
    )
    incoming: list[bytes] = [
        _decoder_wire_frame(
            plan_sha256,
            0,
            "PRE_ROOT_SYSCALL_BEGIN",
            policy.policy_sha256,
            _uint(len(policy.rules)),
            version="v5d8g",
        )
    ]
    sequence = 1
    for rule in policy.rules:
        matching = next(
            row
            for row in maps
            if row.path == rule.object_path
            and row.file_offset
            <= rule.syscall_instruction_file_offset
            < row.file_offset + row.end - row.start
        )
        bias = biases[rule.object_index]
        return_value = -rule.expected_errno if rule.expected_errno else 0
        syscall_number = rule.syscall_number + (
            1 if mutate_ordinal == rule.ordinal else 0
        )
        incoming.append(_decoder_wire_frame(
            plan_sha256,
            sequence,
            "PRE_ROOT_SYSCALL_ROW",
            _uint(rule.ordinal),
            _uint(bias + rule.post_instruction_virtual_address),
            _uint(0x70000000 - rule.ordinal * 16),
            _uint(rule.object_index),
            _uint(8),
            _uint(1),
            _uint(1000 + rule.object_index),
            _uint(object_policy.manifest.objects[rule.object_index].size),
            _uint(matching.start),
            _uint(matching.end),
            _uint(matching.file_offset),
            _uint(rule.syscall_instruction_file_offset),
            _uint(syscall_number),
            *(_uint(0) for _ in range(6)),
            _uint(return_value & ((1 << 64) - 1)),
            _uint(int(rule.expected_errno is not None)),
            version="v5d8g",
        ))
        sequence += 1
    incoming.append(_decoder_wire_frame(
        plan_sha256,
        sequence,
        "PRE_ROOT_SYSCALL_END",
        policy.policy_sha256,
        _uint(len(policy.rules)),
        version="v5d8g",
    ))
    transport = ScriptedTransport(incoming)
    driver = live_transport._Driver(
        transport,
        nonce=NONCE,
        plan_sha256=plan_sha256,
        version="v5d8g",
        deadline=10.0,
        clock=lambda: 0.0,
    )
    anchor = live_transport.LiveDecoderRootAnchor(
        73,
        ordered.root_entry_rip,
        0x70001000,
        0x70002000,
        0,
        0x700000000000,
        ordered.root_block_sha256,
        ordered.policy_sha256,
    )
    inputs = live_transport.CurrentRunZeroSyscallSessionInputs(
        policy.metadata["trace_all_launcher_sha256"],
        policy,
        "f" * 64,
    )
    return driver, transport, plan, anchor, seal, inputs


def test_v5d8g_binds_current_run_pre_root_match_before_any_resume() -> None:
    driver, transport, plan, anchor, seal, inputs = (
        _current_run_pre_root_fixture()
    )

    bound = live_transport._parse_current_run_pre_root_match(
        driver,
        inputs=inputs,
        plan=plan,
        parent_identity=(1, 99),
        root_anchor=anchor,
        object_seal=seal,
    )

    assert bound.pre_root_policy_sha256 == inputs.pre_root_policy.policy_sha256
    assert len(bound.pre_root_policy_match_sha256) == 64
    assert bound.calibration_zero_observation_sha256 == "f" * 64
    assert driver.resume_commands == 0
    assert not transport.writes
    assert not transport.incoming


def test_v5d8g_rejects_one_current_run_syscall_mutation_before_resume() -> None:
    driver, transport, plan, anchor, seal, inputs = (
        _current_run_pre_root_fixture(mutate_ordinal=17)
    )

    with pytest.raises(LiveTraceTransportError, match="did not match D8H"):
        live_transport._parse_current_run_pre_root_match(
            driver,
            inputs=inputs,
            plan=plan,
            parent_identity=(1, 99),
            root_anchor=anchor,
            object_seal=seal,
        )

    assert driver.resume_commands == 0
    assert not transport.writes


def _v5d8e_syscall_path_fixture(
    monkeypatch: pytest.MonkeyPatch,
    *,
    trace_tag_delta: int = 0,
) -> tuple[
    live_transport._Driver,
    ScriptedTransport,
    object,
    live_transport.LiveDecoderRootAnchor,
    object,
    tuple[object, ...],
]:
    _pin_collected_collector_modules(monkeypatch)
    sealed = collector_snapshot_fixture()
    syscall_rip = (
        COLLECTOR_LIBC_BIAS + COLLECTOR_LIBC_SYSCALL.virtual_address
    )
    syscall_next_rip = (
        COLLECTOR_LIBC_BIAS + COLLECTOR_LIBC_SYSCALL_NEXT.virtual_address
    )
    anchor = live_transport.LiveDecoderRootAnchor(
        sealed.snapshot_pid,
        syscall_rip,
        0x9000,
        0xA000,
        0,
        COLLECTOR_LIBC_BIAS,
        COLLECTOR_ORDERED.root_block_sha256,
        COLLECTOR_ORDERED.policy_sha256,
    )
    monkeypatch.setattr(
        collector_trace,
        "begin_collector_trace",
        lambda snapshot, initial: collector_trace.CollectorTraceSession(
            collector_trace._SESSION_TOKEN,
            snapshot=snapshot,
            initial_stop=initial,
        ),
    )
    policy = startup_syscall.build_startup_syscall_policy(
        sealed,
        protected_start_rip=COLLECTOR_ORDERED.root_return_rip,
        trace_tag=0xD8E,
        rules=tuple(
            startup_syscall.StartupSyscallRule(syscall_rip, 9)
            for _ in range(startup_syscall.RETURNING_STARTUP_SYSCALLS)
        ),
    )
    session = startup_syscall.begin_startup_syscall_session(
        policy,
        tid=anchor.tid,
    )
    for ordinal in range(startup_syscall.RETURNING_STARTUP_SYSCALLS - 1):
        entry = startup_syscall.SeccompEntry(
            anchor.tid,
            startup_syscall.PTRACE_SYSCALL_INFO_SECCOMP,
            startup_syscall.AUDIT_ARCH_X86_64,
            policy.syscall_ips[ordinal],
            anchor.rsp,
            policy.rules[ordinal].syscall_number,
            (1, 2, 3, 4, 5, 6),
            policy.trace_tag,
        )
        session.observe_seccomp_entry(entry)
        session.observe_syscall_exit(startup_syscall.SyscallExit(
            anchor.tid,
            startup_syscall.PTRACE_SYSCALL_INFO_EXIT,
            startup_syscall.AUDIT_ARCH_X86_64,
            entry.instruction_pointer,
            entry.stack_pointer,
            0,
            False,
        ))

    reference = collector_trace.begin_collector_trace(
        sealed,
        collector_trace.CollectorStopState(
            anchor.tid,
            anchor.rip,
            anchor.rsp,
            anchor.ssp,
        ),
    )
    syscall_block = sealed.block_at(syscall_rip)
    assert syscall_block is not None
    syscall_bytes = b"\x0f\x05"
    syscall_ticket = reference.prepare_resume(
        syscall_bytes,
        lambda _address: 0,
    )
    syscall_after = collector_trace.CollectorStopState(
        anchor.tid,
        syscall_next_rip,
        syscall_ticket.expected_rsp,
        syscall_ticket.expected_ssp,
    )
    syscall_transition = reference.complete_stop(
        syscall_ticket,
        syscall_after,
        lambda _address: 0,
    )
    return_rip = COLLECTOR_ORDERED.root_return_rip
    return_word = return_rip.to_bytes(8, "little")
    ret_block = sealed.block_at(syscall_next_rip)
    assert ret_block is not None
    ret_bytes = b"\xc3"
    ret_ticket = reference.prepare_resume(
        ret_bytes,
        lambda _address: return_rip,
    )
    final = collector_trace.CollectorStopState(
        anchor.tid,
        return_rip,
        ret_ticket.expected_rsp,
        ret_ticket.expected_ssp,
    )
    ret_transition = reference.complete_stop(
        ret_ticket,
        final,
        lambda _address: 0,
    )
    plan_sha256 = "d" * 64
    ticket_zero = "0" * 64
    assert ticket_zero != syscall_ticket.ticket_sha256
    incoming = [
        _decoder_wire_frame(
            plan_sha256, 1, "MEM", _uint(syscall_rip), "2",
            syscall_bytes.hex(), version="v5d8e",
        ),
        _decoder_wire_frame(
            plan_sha256, 3, "SYSCALL_ENTRY",
            policy.policy_sha256, syscall_ticket.ticket_sha256,
            _uint(anchor.tid),
            _uint(startup_syscall.PTRACE_SYSCALL_INFO_SECCOMP),
            _uint(startup_syscall.AUDIT_ARCH_X86_64),
            _uint(policy.syscall_ips[-1]), _uint(anchor.rsp), "9",
            "1", "2", "3", "4", "5", "6",
            _uint(policy.trace_tag + trace_tag_delta), version="v5d8e",
        ),
        _decoder_wire_frame(
            plan_sha256, 5, "SYSCALL_EXIT",
            policy.policy_sha256, syscall_ticket.ticket_sha256,
            _uint(anchor.tid),
            _uint(startup_syscall.PTRACE_SYSCALL_INFO_EXIT),
            _uint(startup_syscall.AUDIT_ARCH_X86_64),
            _uint(policy.syscall_ips[-1]), _uint(anchor.rsp), "0", "0",
            version="v5d8e",
        ),
        _decoder_wire_frame(
            plan_sha256, 6, "COLLECTOR_STOP",
            sealed.snapshot_sha256, syscall_ticket.ticket_sha256,
            _uint(syscall_after.tid), _uint(syscall_after.rip),
            _uint(syscall_after.rsp), _uint(syscall_after.ssp),
            version="v5d8e",
        ),
        _decoder_wire_frame(
            plan_sha256, 8, "MEM", _uint(syscall_next_rip), "1",
            ret_bytes.hex(), version="v5d8e",
        ),
        _decoder_wire_frame(
            plan_sha256, 10, "MEM", _uint(syscall_after.rsp), "8",
            return_word.hex(), version="v5d8e",
        ),
        _decoder_wire_frame(
            plan_sha256, 12, "MEM", _uint(syscall_after.ssp), "8",
            return_word.hex(), version="v5d8e",
        ),
        _decoder_wire_frame(
            plan_sha256, 14, "COLLECTOR_STOP",
            sealed.snapshot_sha256, ret_ticket.ticket_sha256,
            _uint(final.tid), _uint(final.rip), _uint(final.rsp),
            _uint(final.ssp), version="v5d8e",
        ),
    ]
    transport = ScriptedTransport(incoming)
    driver = live_transport._Driver(
        transport,
        nonce=NONCE,
        plan_sha256=plan_sha256,
        version="v5d8e",
        deadline=10.0,
        clock=lambda: 0.0,
    )
    return (
        driver,
        transport,
        sealed,
        anchor,
        session,
        (syscall_transition, ret_transition),
    )


def test_v5d8e_mints_policy_only_from_exact_runtime_seals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _pin_collected_collector_modules(monkeypatch)
    _pin_collected_live_decoder_module(monkeypatch)
    sealed = collector_snapshot_fixture()
    decoder_policy = complete_decoder_policy_fixture()
    _manifest, object_seal = decoder_runtime_evidence(
        root_bytes=DECODER_CLOSED_ROOT_BYTES,
        libc_bytes=DECODER_CLOSED_LIBC_BYTES,
    )
    decoder_seal = bind_live_decoder_runtime(decoder_policy, object_seal)
    syscall_rip = (
        COLLECTOR_LIBC_BIAS + COLLECTOR_LIBC_SYSCALL.virtual_address
    )

    def build_policy(snapshot: object, seal: object, deadline: float) -> object:
        assert snapshot is sealed
        assert seal is decoder_seal
        assert deadline == 9.0
        return startup_syscall.build_startup_syscall_policy(
            sealed,
            protected_start_rip=COLLECTOR_ORDERED.root_return_rip,
            trace_tag=0xD8E,
            rules=tuple(
                startup_syscall.StartupSyscallRule(syscall_rip, 9)
                for _ in range(startup_syscall.RETURNING_STARTUP_SYSCALLS)
            ),
        )

    policy, session = live_transport._bind_startup_syscall_session(
        collector_snapshot=sealed,
        decoder_seal=decoder_seal,
        builder=build_policy,
        deadline_monotonic=9.0,
        tid=sealed.snapshot_pid,
    )

    assert policy.collector_snapshot_sha256 == sealed.snapshot_sha256
    assert session.policy_sha256 == policy.policy_sha256
    assert session.ordinal == 0
    assert session.phase == "startup"


def test_v5d8e_rejects_wrong_policy_builder_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _pin_collected_collector_modules(monkeypatch)
    _pin_collected_live_decoder_module(monkeypatch)
    sealed = collector_snapshot_fixture()
    decoder_policy = complete_decoder_policy_fixture()
    _manifest, object_seal = decoder_runtime_evidence(
        root_bytes=DECODER_CLOSED_ROOT_BYTES,
        libc_bytes=DECODER_CLOSED_LIBC_BYTES,
    )
    decoder_seal = bind_live_decoder_runtime(decoder_policy, object_seal)

    with pytest.raises(LiveTraceTransportError, match="wrong exact type"):
        live_transport._bind_startup_syscall_session(
            collector_snapshot=sealed,
            decoder_seal=decoder_seal,
            builder=lambda _snapshot, _seal, _deadline: object(),
            deadline_monotonic=9.0,
            tid=sealed.snapshot_pid,
        )


def test_v5d8e_pairs_live_syscall_frames_inside_d8a_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    driver, transport, sealed, anchor, session, expected = (
        _v5d8e_syscall_path_fixture(monkeypatch)
    )

    transitions, replay_rows, transcript = (
        live_transport._drive_collector_startup_path(
            driver,
            collector_snapshot=sealed,
            root_anchor=anchor,
            main_target_rip=(
                COLLECTOR_LIBC_BIAS
                + COLLECTOR_LIBC_SYSCALL_NEXT.virtual_address
            ),
            terminal_target_rip=COLLECTOR_ORDERED.root_return_rip,
            startup_syscall_session=session,
        )
    )

    assert transitions == expected
    assert len(replay_rows) == 2
    assert transcript
    assert session.ordinal == startup_syscall.RETURNING_STARTUP_SYSCALLS
    assert _kinds(transport.writes) == [
        b"READ",
        b"COLLECTOR_SYSCALL_STEP",
        b"SYSCALL_EXIT_GO",
        b"READ",
        b"READ",
        b"READ",
        b"COLLECTOR_STEP",
        b"STARTUP_GO",
    ]
    assert driver.resume_commands == 4
    assert not transport.incoming


def test_v5d8e_binds_bounded_preroot_bootstrap_without_site_authority() -> None:
    plan_sha256 = "d" * 64
    transport = ScriptedTransport([_decoder_wire_frame(
        plan_sha256,
        0,
        "BOOTSTRAP_SYSCALLS",
        "1c",
        "1",
        "0",
        "1",
        version="v5d8e",
    )])
    driver = live_transport._Driver(
        transport,
        nonce=NONCE,
        plan_sha256=plan_sha256,
        version="v5d8e",
        deadline=10.0,
        clock=lambda: 0.0,
    )

    assert live_transport._parse_bootstrap_syscalls(driver) == 28
    assert not transport.incoming


@pytest.mark.parametrize(
    "fields",
    (
        ("1b", "1", "0", "1"),
        ("1c", "0", "0", "1"),
        ("1c", "1", "1", "1"),
        ("1c", "1", "0", "0"),
    ),
)
def test_v5d8e_rejects_forged_preroot_bootstrap(
    fields: tuple[str, str, str, str],
) -> None:
    plan_sha256 = "d" * 64
    driver = live_transport._Driver(
        ScriptedTransport([_decoder_wire_frame(
            plan_sha256,
            0,
            "BOOTSTRAP_SYSCALLS",
            *fields,
            version="v5d8e",
        )]),
        nonce=NONCE,
        plan_sha256=plan_sha256,
        version="v5d8e",
        deadline=10.0,
        clock=lambda: 0.0,
    )

    with pytest.raises(LiveTraceTransportError, match="bootstrap"):
        live_transport._parse_bootstrap_syscalls(driver)


def test_v5d8e_rejects_forged_seccomp_tag_before_exit_resume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    driver, transport, sealed, anchor, session, _expected = (
        _v5d8e_syscall_path_fixture(monkeypatch, trace_tag_delta=1)
    )

    with pytest.raises(
        LiveTraceTransportError,
        match="collector startup path failed",
    ):
        live_transport._drive_collector_startup_path(
            driver,
            collector_snapshot=sealed,
            root_anchor=anchor,
            main_target_rip=(
                COLLECTOR_LIBC_BIAS
                + COLLECTOR_LIBC_SYSCALL_NEXT.virtual_address
            ),
            terminal_target_rip=COLLECTOR_ORDERED.root_return_rip,
            startup_syscall_session=session,
        )

    assert _kinds(transport.writes) == [
        b"READ",
        b"COLLECTOR_SYSCALL_STEP",
    ]
    assert driver.resume_commands == 1


def test_v5d8e_protected_window_rejects_syscall_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _pin_collected_collector_modules(monkeypatch)
    sealed = collector_snapshot_fixture()
    syscall_rip = (
        COLLECTOR_LIBC_BIAS + COLLECTOR_LIBC_SYSCALL.virtual_address
    )
    policy = startup_syscall.build_startup_syscall_policy(
        sealed,
        protected_start_rip=COLLECTOR_ORDERED.root_return_rip,
        trace_tag=0xD8E,
        rules=tuple(
            startup_syscall.StartupSyscallRule(syscall_rip, 9)
            for _ in range(startup_syscall.RETURNING_STARTUP_SYSCALLS)
        ),
    )
    session = startup_syscall.begin_startup_syscall_session(policy, tid=73)
    for ordinal in range(startup_syscall.RETURNING_STARTUP_SYSCALLS):
        entry = startup_syscall.SeccompEntry(
            73, startup_syscall.PTRACE_SYSCALL_INFO_SECCOMP,
            startup_syscall.AUDIT_ARCH_X86_64, policy.syscall_ips[ordinal],
            0x9000, 9, (0, 0, 0, 0, 0, 0), policy.trace_tag,
        )
        session.observe_seccomp_entry(entry)
        session.observe_syscall_exit(startup_syscall.SyscallExit(
            73, startup_syscall.PTRACE_SYSCALL_INFO_EXIT,
            startup_syscall.AUDIT_ARCH_X86_64, entry.instruction_pointer,
            entry.stack_pointer, 0, False,
        ))
    session.enter_protected_window(collector_trace.CollectorStopState(
        73, COLLECTOR_ORDERED.root_return_rip, 0x9000, 0xA000,
    ))
    incoming = [_decoder_wire_frame(
        "d" * 64, 0, "SYSCALL_ENTRY", policy.policy_sha256, "0" * 64,
        "49", "3", _uint(startup_syscall.AUDIT_ARCH_X86_64),
        _uint(policy.syscall_ips[0]), "9000", "9",
        "0", "0", "0", "0", "0", "0", _uint(policy.trace_tag),
        version="v5d8e",
    )]
    driver = live_transport._Driver(
        ScriptedTransport(incoming), nonce=NONCE, plan_sha256="d" * 64,
        version="v5d8e", deadline=10.0, clock=lambda: 0.0,
    )

    with pytest.raises(
        LiveTraceTransportError,
        match="protected candidate window",
    ):
        live_transport._parse_protected_stop(
            driver,
            startup_syscall_session=session,
        )


def test_v5d1_rejects_graphless_seal_for_complete_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _pin_collected_live_decoder_module(monkeypatch)
    complete_policy = complete_decoder_policy_fixture()
    graphless_policy = complete_decoder_policy_fixture(
        bind_complete_graph=False,
    )
    _manifest, object_seal = decoder_runtime_evidence(
        root_bytes=DECODER_CLOSED_ROOT_BYTES,
        libc_bytes=DECODER_CLOSED_LIBC_BYTES,
    )
    graphless_seal = bind_live_decoder_runtime(graphless_policy, object_seal)
    driver = live_transport._Driver(
        ScriptedTransport([]),
        nonce=NONCE,
        plan_sha256="d" * 64,
        version="v5d1",
        deadline=10.0,
        clock=lambda: 0.0,
    )

    with pytest.raises(
        LiveTraceTransportError,
        match="differs from root runtime binding",
    ):
        live_transport._bind_decoder_session(
            driver,
            decoder_policy=complete_policy,
            decoder=lambda _values, _seal, _deadline: graphless_seal,
            object_bytes=(
                DECODER_CLOSED_ROOT_BYTES,
                DECODER_CLOSED_LIBC_BYTES,
            ),
            root_object_seal=object_seal,
        )
    assert driver.resume_commands == 0
    assert driver.transport.writes == []


def test_v5d1_decoder_bind_rejects_wrong_type_and_parent_echo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _pin_collected_live_decoder_module(monkeypatch)
    policy = decoder_policy_fixture()
    _manifest, object_seal = decoder_runtime_evidence()
    plan_sha256 = "d" * 64
    driver = live_transport._Driver(
        ScriptedTransport([]),
        nonce=NONCE,
        plan_sha256=plan_sha256,
        version="v5d1",
        deadline=10.0,
        clock=lambda: 0.0,
    )
    with pytest.raises(LiveTraceTransportError, match="callback failed: TypeError"):
        live_transport._bind_decoder_session(
            driver,
            decoder_policy=policy,
            decoder=lambda _values, _seal: object(),
            object_bytes=(DECODER_ROOT_BYTES, DECODER_LIBC_BYTES),
            root_object_seal=object_seal,
        )
    assert driver.resume_commands == 0

    with pytest.raises(LiveTraceTransportError, match="wrong exact seal"):
        live_transport._bind_decoder_session(
            driver,
            decoder_policy=policy,
            decoder=lambda _values, _seal, _deadline: object(),
            object_bytes=(DECODER_ROOT_BYTES, DECODER_LIBC_BYTES),
            root_object_seal=object_seal,
        )
    assert driver.resume_commands == 0

    expected = bind_live_decoder_runtime(policy, object_seal)
    transport = ScriptedTransport([
        _decoder_wire_frame(
            plan_sha256,
            1,
            "DECODER_BOUND",
            policy.policy_sha256,
            object_seal.digest(),
            "0" * 64,
        )
    ])
    driver = live_transport._Driver(
        transport,
        nonce=NONCE,
        plan_sha256=plan_sha256,
        version="v5d1",
        deadline=10.0,
        clock=lambda: 0.0,
    )
    with pytest.raises(LiveTraceTransportError, match="echo differs"):
        live_transport._bind_decoder_session(
            driver,
            decoder_policy=policy,
            decoder=lambda _values, _seal, _deadline: expected,
            object_bytes=(DECODER_ROOT_BYTES, DECODER_LIBC_BYTES),
            root_object_seal=object_seal,
        )
    assert _kinds(transport.writes) == [b"BIND_DECODER"]
    assert driver.resume_commands == 0


def test_v5d1_streams_each_held_object_in_canonical_bounded_chunks() -> None:
    _manifest, object_seal = decoder_runtime_evidence()
    source = (DECODER_ROOT_BYTES, DECODER_LIBC_BYTES)

    class ObjectReader:
        def __init__(self, *, truncate: bool = False) -> None:
            self.truncate = truncate
            self.reads: list[tuple[int, int, int]] = []

        def read_object(self, index: int, offset: int, size: int) -> bytes:
            self.reads.append((index, offset, size))
            value = source[index][offset:offset + size]
            if self.truncate and index == 1 and offset + size == len(source[1]):
                return value[:-1]
            return value

    reader = ObjectReader()
    result = live_transport._read_all_held_object_bytes(
        reader, object_seal.held_objects
    )
    assert result == source
    assert all(0 < size <= 4096 for _index, _offset, size in reader.reads)
    for index, value in enumerate(source):
        rows = [row for row in reader.reads if row[0] == index]
        assert [offset for _index, offset, _size in rows] == list(
            range(0, len(value), 4096)
        )

    with pytest.raises(LiveTraceTransportError, match="bytes differ"):
        live_transport._read_all_held_object_bytes(
            ObjectReader(truncate=True), object_seal.held_objects
        )


def test_module_has_no_execution_or_verdict_authority_imports() -> None:
    import src.verification.forward_edge_live_transport as module

    source = inspect.getsource(module)
    assert "subprocess" not in source
    assert "docker" not in source.lower()
    assert "forced_edge_audit" not in source
    assert "admit_c_quad" not in source
    assert "PTRACE_" not in source
    assert "verdict authority" in source
