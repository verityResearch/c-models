"""Tests for the standalone, non-authoritative Phase-1D5 F6 audit row."""

from __future__ import annotations

import importlib.util
import hashlib
import json
import os
import platform
from pathlib import Path
import re
import shutil
import subprocess
from types import MappingProxyType, SimpleNamespace
from typing import Any

import pytest

from strict_c_pipeline.src.verification.forward_edge_disassembly import (
    ExactDecodedInstruction,
    ExactDecodedSpan,
    ExactSpan,
    ExactSpanManifest,
    ExecutableSegment,
)
from strict_c_pipeline.src.verification import forward_edge_tool_runner as decoder_runner
from strict_c_pipeline.src.verification.forward_edge_tool_runner import (
    ImmutableObjectDecodeRequest,
    ImmutableObjectDecodeResult,
)


SCRIPT = (
    Path(__file__).parents[1]
    / "audits"
    / "forward_edge_f6_phase1d1_probe.py"
)
SPEC = importlib.util.spec_from_file_location(
    "forward_edge_f6_phase1d1_probe", SCRIPT
)
assert SPEC is not None and SPEC.loader is not None
PROBE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PROBE)

POLICY = PROBE.make_phase1d4_safe_fixture_live_object_policy()
STARTUP_POLICY = PROBE.make_phase1d5_safe_fixture_ordered_startup_policy()
EAGER_POLICY = PROBE.make_phase1d5_eager_safe_fixture_live_object_policy()
EAGER_STARTUP_POLICY = (
    PROBE.make_phase1d5_eager_safe_fixture_ordered_startup_policy()
)
IMAGE = POLICY.image_sha256
APP_SHA = POLICY.manifest.objects[0].sha256
LAUNCHER_SHA = "c" * 64
PLAN_SHA = "d" * 64
MANIFEST_SHA = "e" * 64
CALLER_DIGEST = "f" * 64
OBJECT_SEAL_SHA = "1" * 64
CALLER_CALL_RIP = STARTUP_POLICY.caller_rip + 8
WRAPPER_RIP = STARTUP_POLICY.caller_rip - 0x17
CALLER_RETURN_RIP = CALLER_CALL_RIP + 5
LIBC_BIAS = 0x7F0000000000
AUTHORITY = {
    "local": True,
    "context": "default",
    "endpoint": "unix:///run/docker.sock",
    "socket_path": "/run/docker.sock",
    "socket_device": 1,
    "socket_inode": 2,
    "socket_uid": 0,
    "socket_mode": 0o660,
    "daemon_id": "00000000-b077-42a3-8aa4-780f7319965c",
}
DOCKER_PREFIX = ("/usr/bin/docker", "--host", "unix:///run/docker.sock")


def _asan_writer_live_result(
    *,
    plan_sha256: str = "9" * 64,
    observation_count: int = 2,
) -> dict[str, Any]:
    observations = [
        {"ordinal": ordinal} for ordinal in range(observation_count)
    ]
    return {
        "asan_writer_monitor_plan_sha256": plan_sha256,
        "asan_writer_runtime_observations": observations,
        "asan_writer_runtime_observation_count": observation_count,
        "asan_writer_runtime_writes_observed": True,
        "asan_writer_complete_history_bound": False,
        "asan_writer_terminal_targets_bound": False,
    }


def test_bind_asan_writer_runtime_result_forwards_exact_evidence() -> None:
    live = _asan_writer_live_result()
    result: dict[str, Any] = {}
    plan = SimpleNamespace(
        plan_sha256="9" * 64, registration_count=2
    )

    PROBE._bind_asan_writer_runtime_result(result, live, plan)

    assert result == live
    assert result["asan_writer_runtime_observations"] is live[
        "asan_writer_runtime_observations"
    ]


@pytest.mark.parametrize(
    ("key", "value"),
    (
        ("asan_writer_monitor_plan_sha256", "8" * 64),
        ("asan_writer_runtime_observation_count", 1),
        ("asan_writer_runtime_writes_observed", False),
        ("asan_writer_complete_history_bound", True),
        ("asan_writer_terminal_targets_bound", True),
    ),
)
def test_bind_asan_writer_runtime_result_rejects_changed_evidence(
    key: str,
    value: object,
) -> None:
    live = _asan_writer_live_result()
    live[key] = value
    plan = SimpleNamespace(
        plan_sha256="9" * 64, registration_count=2
    )

    with pytest.raises(
        RuntimeError,
        match="changed across the F6 probe boundary",
    ):
        PROBE._bind_asan_writer_runtime_result({}, live, plan)


def test_bind_asan_writer_runtime_result_rejects_unplanned_evidence() -> None:
    with pytest.raises(RuntimeError, match="invented ASAN writer evidence"):
        PROBE._bind_asan_writer_runtime_result(
            {}, _asan_writer_live_result(), None
        )


def _decoded_span(start: int, end: int, *, indirect: bool) -> ExactDecodedSpan:
    raw_rows: list[tuple[int, bytes, str, str, int, str]] = []
    cursor = start
    if indirect:
        raw_rows.append((cursor, b"\xff\xd0", "call", "rax", -8, "call_indirect"))
        cursor += 2
    while cursor < end:
        raw_rows.append((cursor, b"\x90", "nop", "", 0, "none"))
        cursor += 1
    instructions = tuple(
        ExactDecodedInstruction(
            address,
            raw,
            mnemonic,
            operands,
            stack_delta,
            terminator,
            address + len(raw),
            None,
            "explicit_indirect" if terminator == "call_indirect" else "none",
            PROBE.hashlib.sha256(raw).hexdigest(),
        )
        for address, raw, mnemonic, operands, stack_delta, terminator in raw_rows
    )
    raw = b"".join(item.raw_bytes for item in instructions)
    return ExactDecodedSpan(
        ExactSpan(start, end),
        instructions,
        PROBE.hashlib.sha256(raw).hexdigest(),
    )


def _decoder_result(
    object_index: int,
    spans: tuple[ExactDecodedSpan, ...],
) -> ImmutableObjectDecodeResult:
    planned = POLICY.manifest.objects[object_index]
    elf_type = "ET_EXEC" if planned.elf_type == 2 else "ET_DYN"
    request = ImmutableObjectDecodeRequest(
        object_index,
        planned.canonical_path,
        planned.sha256,
        elf_type,
        tuple(item.span for item in spans),
    )
    manifest = ExactSpanManifest(
        image_sha256=POLICY.image_sha256,
        tool_versions=PROBE._PINNED_TOOLS,
        elf_sha256=planned.sha256,
        elf_type=elf_type,
        executable_segments=tuple(
            ExecutableSegment(
                item.virtual_address,
                item.memory_size,
                item.file_offset,
                item.file_size,
                "RE",
                item.alignment,
            )
            for item in planned.executable_segments
        ),
        decoded_spans=tuple(sorted(spans)),
    )
    return ImmutableObjectDecodeResult(
        decoder_runner._DECODE_RESULT_TOKEN,
        request,
        manifest,
    )


def _decoder_policy() -> Any:
    libc_index = next(
        index
        for index, item in enumerate(POLICY.manifest.objects)
        if item.canonical_path == STARTUP_POLICY.libc_path
    )
    root_site = PROBE.ObjectRelativeLocation(0, STARTUP_POLICY.root_call_rip)
    libc_target = PROBE.ObjectRelativeLocation(
        libc_index, STARTUP_POLICY.libc_start_main_offset
    )
    libc_site = PROBE.ObjectRelativeLocation(
        libc_index, STARTUP_POLICY.main_call_offset
    )
    main_target = PROBE.ObjectRelativeLocation(0, STARTUP_POLICY.caller_rip)
    root_spans = tuple(sorted((
        _decoded_span(
            STARTUP_POLICY.root_call_rip,
            STARTUP_POLICY.root_return_rip,
            indirect=True,
        ),
        _decoded_span(
            STARTUP_POLICY.caller_rip,
            STARTUP_POLICY.caller_rip + 4,
            indirect=False,
        ),
    )))
    libc_spans = tuple(sorted((
        _decoded_span(
            STARTUP_POLICY.main_call_offset,
            STARTUP_POLICY.main_return_offset,
            indirect=True,
        ),
        _decoded_span(
            STARTUP_POLICY.libc_start_main_offset,
            STARTUP_POLICY.libc_start_main_offset + 4,
            indirect=False,
        ),
    )))
    rules = tuple(sorted((
        PROBE.IndirectSiteRule(
            root_site,
            "call_indirect",
            (libc_target,),
            "root_startup_singleton",
            STARTUP_POLICY.policy_sha256,
            PROBE._decoder_authority_pin(
                STARTUP_POLICY,
                site=root_site,
                terminator="call_indirect",
                allowed_targets=(libc_target,),
                authority_kind="root_startup_singleton",
            ),
        ),
        PROBE.IndirectSiteRule(
            libc_site,
            "call_indirect",
            (main_target,),
            "libc_main_call_singleton",
            STARTUP_POLICY.policy_sha256,
            PROBE._decoder_authority_pin(
                STARTUP_POLICY,
                site=libc_site,
                terminator="call_indirect",
                allowed_targets=(main_target,),
                authority_kind="libc_main_call_singleton",
            ),
        ),
    )))
    decoded = tuple(sorted(
        (
            _decoder_result(0, root_spans),
            _decoder_result(libc_index, libc_spans),
        ),
        key=lambda item: item.request.object_index,
    ))
    return PROBE.build_live_decoder_policy(
        POLICY.manifest,
        decoded,
        rules,
        object_policy_sha256=POLICY.policy_sha256,
        expected_closure_sha256=POLICY.expected_closure_sha256,
        root_startup_site=root_site,
        libc_start_main_target=libc_target,
        libc_main_call_site=libc_site,
        main_target=main_target,
        candidate_object_indexes=(0,),
    )


def _decoder_seal_evidence(decoder_policy: Any) -> tuple[dict[str, Any], str]:
    load_biases = []
    for index, elf_type in enumerate(decoder_policy.object_elf_types):
        bias = 0 if elf_type == "ET_EXEC" else 0x6000_0000 + index * 0x100000
        load_biases.append([index, bias])
    load_biases[decoder_policy.libc_start_main_target.object_index][1] = LIBC_BIAS
    by_index = dict(load_biases)
    runtime_spans = []
    for span in decoder_policy.decoder_spans:
        bias = by_index[span.location.object_index]
        runtime_spans.append({
            "decode_manifest_sha256": span.decode_manifest_sha256,
            "end_virtual_address": span.end_virtual_address,
            "load_bias": bias,
            "object_index": span.location.object_index,
            "raw_sha256": span.raw_sha256,
            "runtime_end": bias + span.end_virtual_address,
            "runtime_start": bias + span.location.virtual_address,
            "start_virtual_address": span.location.virtual_address,
        })
    evidence = {
        "backend": PROBE.SEAL_BACKEND,
        "confinement_complete": False,
        "gap_free_history": False,
        "live_collector_provenance_bound": False,
        "load_biases": load_biases,
        "load_biases_bound": True,
        "non_authoritative": True,
        "policy_sha256": decoder_policy.policy_sha256,
        "rollout_authority": False,
        "runtime_object_seal_bound": True,
        "runtime_object_seal_sha256": OBJECT_SEAL_SHA,
        "runtime_spans": runtime_spans,
        "schema_version": PROBE.SEAL_SCHEMA_VERSION,
        "snapshot_pid": 17,
        "snapshot_sha256": "6" * 64,
        "snapshot_start_time_ticks": 123,
        "verifier_authority": False,
    }
    encoded = json.dumps(
        evidence, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")
    return evidence, PROBE.hashlib.sha256(encoded).hexdigest()


def _credential_evidence(
    *, supervisor_filters: int = 1, candidate_filters: int = 2
) -> dict[str, Any]:
    """Return the exact Phase-1D1 supervisor/candidate credential boundary."""
    return {
        "supervisor": {
            "uids": [0, 0, 0, 0],
            "gids": [0, 0, 0, 0],
            "supplementary_groups": [],
            "cap_inheritable": 0,
            "cap_permitted": 0x10000080024,
            "cap_effective": 0x10000080024,
            "cap_bounding": 0x10000080024,
            "cap_ambient": 0,
            "no_new_privs": 1,
            "seccomp_mode": 2,
            "seccomp_filters": supervisor_filters,
        },
        "candidate": {
            "uids": [65_534, 65_534, 65_534, 65_534],
            "gids": [65_534, 65_534, 65_534, 65_534],
            "supplementary_groups": [],
            "cap_inheritable": 0,
            "cap_permitted": 0,
            "cap_effective": 0,
            "cap_bounding": 0,
            "cap_ambient": 0,
            "no_new_privs": 1,
            "seccomp_mode": 2,
            "seccomp_filters": candidate_filters,
        },
        "uid_separated": True,
        "gid_separated": True,
        "seccomp_filter_delta": 1,
    }


def _live_result(
    credential_evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "schema": "forward-edge-held-trace-capability-v5c1",
        "backend": "linux-ptrace-held-phase1d5-ordered-startup-x86_64-v5c1",
        "supported": True,
        "non_authoritative": True,
        "execution_lane": "immutable_container",
        "container_image": IMAGE,
        "docker_authority": AUTHORITY,
        "docker_prefix": list(DOCKER_PREFIX),
        "elf_sha256": APP_SHA,
        "launcher_sha256": LAUNCHER_SHA,
        "plan_sha256": PLAN_SHA,
        "live_object_policy_sha256": POLICY.policy_sha256,
        "object_closure_sha256": POLICY.expected_closure_sha256,
        "kernel_policy_sha256": POLICY.expected_kernel_policy_sha256,
        "object_seal_sha256": OBJECT_SEAL_SHA,
        "held_object_count": 5,
        "object_map_count": 25,
        "writable_object_fd_count": 0,
        "load_bias_count": 5,
        "ordered_startup_policy_sha256": STARTUP_POLICY.policy_sha256,
        "ordered_startup_count": 1,
        "main_entry_count": 1,
        "ordered_startup_evidence": {
            "startup_call": {
                "tid": 17,
                "rip_before": STARTUP_POLICY.root_call_rip,
                "rip_after": (
                    LIBC_BIAS + STARTUP_POLICY.libc_start_main_offset
                ),
                "rsp_before": 0xA000,
                "rsp_after": 0x9FF8,
                "ssp_before": 0xB000,
                "ssp_after": 0xAFF8,
                "rbp_after": 0,
                "stack_return_rip": STARTUP_POLICY.root_return_rip,
                "shadow_return_rip": STARTUP_POLICY.root_return_rip,
                "libc_load_bias": LIBC_BIAS,
                "root_block_sha256": STARTUP_POLICY.root_block_sha256,
            },
            "main_entry": {
                "tid": 17,
                "rip": STARTUP_POLICY.caller_rip,
                "rsp": 0x8000,
                "ssp": 0xAFE8,
                "rbp": 0x9000,
                "stack_return_rip": (
                    LIBC_BIAS + STARTUP_POLICY.main_return_offset
                ),
                "shadow_main_return_rip": (
                    LIBC_BIAS + STARTUP_POLICY.main_return_offset
                ),
                "shadow_helper_return_rip": (
                    LIBC_BIAS + STARTUP_POLICY.helper_return_offset
                ),
                "shadow_root_return_rip": STARTUP_POLICY.root_return_rip,
                "libc_rbp": 0x9FF0,
                "helper_return_rip": (
                    LIBC_BIAS + STARTUP_POLICY.helper_return_offset
                ),
                "libc_saved_rbp": 0,
                "libc_return_rip": STARTUP_POLICY.root_return_rip,
                "libc_load_bias": LIBC_BIAS,
            },
            "gap_free_history": False,
            "non_authoritative": True,
        },
        "branch_count": 1,
        "outer_call_count": 1,
        "trusted_call_count": 1,
        "call_count": 0,
        "return_count": 1,
        "step_count": 1,
        "credential_evidence": credential_evidence or _credential_evidence(),
        "outer_call_evidence": {
            "tid": 17,
            "rip_before": CALLER_CALL_RIP,
            "rip_after": WRAPPER_RIP,
            "rsp_before": 0x8010,
            "rsp_after": 0x8008,
            "ssp_before": 0x9010,
            "ssp_after": 0x9008,
            "stack_return_rip": CALLER_RETURN_RIP,
            "shadow_return_rip": CALLER_RETURN_RIP,
            "byte_digest": CALLER_DIGEST,
        },
        "verdict": {
            "clear": True,
            "reason": "authenticated root RET",
            "calls": 0,
            "returns": 1,
            "steps": 1,
        },
        "cleanup_evidence": {
            "pidfd_kill_used": True,
            "tracee_reaped": True,
            "proc_absent": True,
            "waitable_tracees_drained": True,
            "container_removed": True,
        },
    }


def _eager_live_result() -> dict[str, Any]:
    result = _live_result()
    result.update({
        "live_object_policy_sha256": EAGER_POLICY.policy_sha256,
        "object_closure_sha256": EAGER_POLICY.expected_closure_sha256,
        "ordered_startup_policy_sha256": EAGER_STARTUP_POLICY.policy_sha256,
        "app_exec_record_sha256": "7" * 64,
        "environment_sha256": (
            EAGER_POLICY.loader_policy.environment_sha256
        ),
        "loader_policy_sha256": EAGER_POLICY.loader_policy.digest(),
        "environment_seal_sha256": "8" * 64,
        "environment_snapshot_bound": True,
        "eager_binding_requested": True,
    })
    return result


def _live_decoder_result(decoder_policy: Any) -> dict[str, Any]:
    result = _live_result()
    seal_evidence, seal_sha256 = _decoder_seal_evidence(decoder_policy)
    libc_span = next(
        span
        for span in decoder_policy.decoder_spans
        if span.location == decoder_policy.libc_main_call_site
    )
    expected_main_return = LIBC_BIAS + STARTUP_POLICY.main_return_offset
    result.update({
        "schema": "forward-edge-held-trace-capability-v5d1",
        "backend": "linux-ptrace-held-phase1d5d1-decoder-bind-x86_64-v5d1",
        "decoder_policy_sha256": decoder_policy.policy_sha256,
        "decoder_map_sha256": decoder_policy.decoder_map_sha256,
        "decoder_root_object_seal_sha256": OBJECT_SEAL_SHA,
        "decoder_seal_sha256": seal_sha256,
        "decoder_seal_evidence": seal_evidence,
        "decoder_span_count": len(decoder_policy.decoder_spans),
        "indirect_site_rule_count": len(decoder_policy.indirect_site_rules),
        "runtime_indirect_site_count": 2,
        "held_fd_decoder_bound": True,
        "observed_startup_site_targets_bound": True,
        "candidate_indirect_targets_bound": False,
        "live_collector_provenance_bound": False,
        "complete_decoder_graph": False,
        "gap_free_history": False,
        "confinement_complete": False,
        "verifier_authority": False,
        "rollout_authority": False,
        "decoder_root_entry": {
            "tid": 17,
            "rip": STARTUP_POLICY.root_entry_rip,
            "rsp": 0xA008,
            "ssp": 0xB000,
            "libc_load_bias": LIBC_BIAS,
            "root_block_sha256": STARTUP_POLICY.root_block_sha256,
            "ordered_startup_policy_sha256": STARTUP_POLICY.policy_sha256,
        },
        "decoder_libc_main_call": {
            "tid": 17,
            "rip_before": LIBC_BIAS + STARTUP_POLICY.main_call_offset,
            "rip_after": STARTUP_POLICY.caller_rip,
            "rsp_before": 0x8008,
            "rsp_after": 0x8000,
            "ssp_before": 0xAFF0,
            "ssp_after": 0xAFE8,
            "stack_return_rip": expected_main_return,
            "shadow_return_rip": expected_main_return,
            "byte_digest": libc_span.raw_sha256,
        },
    })
    return result


def _entry(symbol: str) -> SimpleNamespace:
    return SimpleNamespace(
        names=(symbol,),
        name=symbol,
        aliases=(),
        symbol_type="T",
    )


class _HeldContext:
    def __init__(self) -> None:
        self.active = False
        self.held = SimpleNamespace(
            manifest=SimpleNamespace(
                elf_sha256=APP_SHA,
                function_entries=(
                    _entry(PROBE._CALLER_SYMBOL),
                    _entry(PROBE._WRAPPER_SYMBOL),
                    _entry(PROBE._TARGET_SYMBOL),
                ),
            ),
            caller_call=SimpleNamespace(
                call_rip=CALLER_CALL_RIP,
                return_rip=CALLER_RETURN_RIP,
                target_rip=WRAPPER_RIP,
            ),
            direct_call=SimpleNamespace(
                wrapper_rip=WRAPPER_RIP,
                call_rip=WRAPPER_RIP + 8,
                return_rip=WRAPPER_RIP + 13,
            ),
            attest=lambda: APP_SHA,
        )

    def __enter__(self) -> Any:
        self.active = True
        return self.held

    def __exit__(self, *_args: object) -> None:
        self.active = False


class _PlanContext(SimpleNamespace):
    """Minimal deterministic launcher-lease context for composition tests."""

    active = False
    closed = False

    def __enter__(self) -> Any:
        self.active = True
        return self

    def __exit__(self, *_args: object) -> None:
        self.active = False
        self.closed = True


def test_fixture_sources_are_exact_symbol_bearing_and_never_stripped(
    tmp_path: Path,
) -> None:
    app, launcher = PROBE._write_fixture_sources(tmp_path)

    assert app.name == "phase1d1_safe.c"
    assert launcher.name == "f6_seccomp_launcher.c"
    assert app.read_text(encoding="ascii") == PROBE._SAFE_APP_SOURCE
    assert launcher.read_text(encoding="ascii") == (
        PROBE._F6_SECCOMP_LAUNCHER_SOURCE
    )
    source = app.read_text(encoding="ascii")
    assert PROBE._TARGET_SYMBOL in source
    assert PROBE._WRAPPER_SYMBOL in source
    assert "int main(void)" in source
    assert "noinline" in source
    assert "noipa" in source
    assert "return cmodels_phase1d1_safe_target(1);" in source
    assert "-fsanitize=address,undefined" in PROBE._APP_FLAGS
    assert "-static-libasan" in PROBE._APP_FLAGS
    assert "-static-libubsan" in PROBE._APP_FLAGS
    assert "-fcf-protection=full" in PROBE._APP_FLAGS
    assert "-mshstk" in PROBE._APP_FLAGS
    assert "-no-pie" in PROBE._APP_FLAGS
    assert "-Wl,-z,shstk" in PROBE._APP_FLAGS
    assert "-DCMODELS_F6_EXTERNAL_TRACER=1" in PROBE._LAUNCHER_FLAGS
    assert "-DCMODELS_F6_TRACE_SYSCALLS=1" not in PROBE._LAUNCHER_FLAGS
    assert "CMODELS_F6_TRACE_SYSCALLS" in PROBE._F6_SECCOMP_LAUNCHER_SOURCE
    assert "SECCOMP_RET_TRACE" in PROBE._F6_SECCOMP_LAUNCHER_SOURCE
    assert "CMODELS_F6_SYSCALL_TRACE_TAG 0x0d8eU" in (
        PROBE._F6_SECCOMP_LAUNCHER_SOURCE
    )
    assert all("strip" not in flag for flag in (*PROBE._APP_FLAGS,
                                                 *PROBE._LAUNCHER_FLAGS))


def test_confined_fixture_source_is_separate_exact_and_fail_closed(
    tmp_path: Path,
) -> None:
    historical = PROBE._SAFE_APP_SOURCE
    app, launcher = PROBE._write_fixture_sources(tmp_path, confined=True)

    assert PROBE._SAFE_APP_SOURCE == historical
    assert app.name == "phase1d5_confined.c"
    assert launcher.name == "f6_seccomp_launcher.c"
    assert app.read_text(encoding="ascii") == PROBE._CONFINED_APP_SOURCE
    source = app.read_text(encoding="ascii")
    assert (
        '.pushsection .text.cmodels_phase1d5_syscall_gadget,\\"ax\\"'
        in source
    )
    assert ".type cmodels_phase1d5_syscall_gadget,@function" in source
    assert ".byte 0x0f,0x05" in source
    assert (
        '.pushsection .rodata.cmodels_phase1d5_kill_filter,\\"a\\"'
        in source
    )
    assert ".type cmodels_phase1d5_kill_filter,@object" in source
    assert ".byte 0x06,0x00,0x00,0x00,0x00,0x00,0x00,0x80" in source
    assert (
        '.pushsection .rodata.cmodels_phase1d5_kill_fprog,\\"a\\"'
        in source
    )
    assert ".type cmodels_phase1d5_kill_fprog,@object" in source
    assert ".short 1" in source
    assert ".zero 6" in source
    assert ".quad cmodels_phase1d5_kill_filter" in source
    assert "sizeof(struct sock_filter) == 8U" in source
    assert "sizeof(struct sock_fprog) == 16U" in source
    assert "SECCOMP_RET_KILL_PROCESS == 0x80000000U" in source

    untouched = tmp_path / "invalid"
    untouched.mkdir()
    with pytest.raises(ValueError, match="confined must be exactly bool"):
        PROBE._write_fixture_sources(untouched, confined=1)
    assert list(untouched.iterdir()) == []


@pytest.mark.skipif(
    platform.system() != "Linux"
    or platform.machine().lower() not in {"x86_64", "amd64"}
    or any(
        shutil.which(tool) is None
        for tool in ("gcc", "nm", "objdump", "readelf")
    ),
    reason="trusted Linux x86_64 ELF tools unavailable",
)
def test_confined_fixture_compiles_to_exact_strong_allocated_symbols(
    tmp_path: Path,
) -> None:
    source, _launcher = PROBE._write_fixture_sources(tmp_path, confined=True)
    executable = tmp_path / "confined-app"
    compile_result = subprocess.run(
        ["gcc", *PROBE._APP_FLAGS, source.name, "-o", executable.name],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=False,
        timeout=30.0,
    )
    assert compile_result.returncode == 0, compile_result.stderr
    assert compile_result.stdout == ""
    assert compile_result.stderr == ""

    nm_result = subprocess.run(
        ["nm", "-S", "--defined-only", executable.name],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=False,
        timeout=10.0,
    )
    assert nm_result.returncode == 0, nm_result.stderr
    symbols: dict[str, tuple[int, int, str]] = {}
    for row in nm_result.stdout.splitlines():
        fields = row.split()
        if len(fields) == 4:
            address, size, symbol_type, name = fields
            symbols[name] = (int(address, 16), int(size, 16), symbol_type)
    assert symbols[PROBE._CONFINED_SYSCALL_GADGET_SYMBOL][1:] == (2, "T")
    assert symbols[PROBE._CONFINED_KILL_FILTER_SYMBOL][1:] == (8, "R")
    assert symbols[PROBE._CONFINED_KILL_FPROG_SYMBOL][1:] == (16, "R")

    def symbol_bytes(symbol: str) -> bytes:
        address, size, _symbol_type = symbols[symbol]
        result = subprocess.run(
            [
                "objdump",
                "-s",
                f"--start-address={address}",
                f"--stop-address={address + size}",
                executable.name,
            ],
            cwd=tmp_path,
            text=True,
            capture_output=True,
            check=False,
            timeout=10.0,
        )
        assert result.returncode == 0, result.stderr
        raw = bytearray()
        for row in result.stdout.splitlines():
            fields = row.split()
            if not fields or not fields[0].isalnum():
                continue
            for field in fields[1:]:
                if not (
                    len(field) in {2, 4, 6, 8}
                    and all(character in "0123456789abcdef" for character in field)
                ):
                    break
                raw.extend(bytes.fromhex(field))
        return bytes(raw[:size])

    assert symbol_bytes(PROBE._CONFINED_SYSCALL_GADGET_SYMBOL) == b"\x0f\x05"
    assert symbol_bytes(PROBE._CONFINED_KILL_FILTER_SYMBOL) == (
        b"\x06\x00\x00\x00\x00\x00\x00\x80"
    )
    filter_address = symbols[PROBE._CONFINED_KILL_FILTER_SYMBOL][0]
    assert symbol_bytes(PROBE._CONFINED_KILL_FPROG_SYMBOL) == (
        b"\x01\x00\x00\x00\x00\x00\x00\x00"
        + filter_address.to_bytes(8, "little")
    )

    readelf_result = subprocess.run(
        ["readelf", "--wide", "--symbols", executable.name],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=False,
        timeout=10.0,
    )
    assert readelf_result.returncode == 0, readelf_result.stderr
    assert (
        "FUNC    GLOBAL DEFAULT"
        in next(
            row for row in readelf_result.stdout.splitlines()
            if PROBE._CONFINED_SYSCALL_GADGET_SYMBOL in row
        )
    )
    for symbol in (
        PROBE._CONFINED_KILL_FILTER_SYMBOL,
        PROBE._CONFINED_KILL_FPROG_SYMBOL,
    ):
        assert "OBJECT  GLOBAL DEFAULT" in next(
            row for row in readelf_result.stdout.splitlines() if symbol in row
        )

    section_indexes: dict[str, int] = {}
    for symbol in (
        PROBE._CONFINED_SYSCALL_GADGET_SYMBOL,
        PROBE._CONFINED_KILL_FILTER_SYMBOL,
        PROBE._CONFINED_KILL_FPROG_SYMBOL,
    ):
        row = next(
            row for row in readelf_result.stdout.splitlines() if symbol in row
        )
        section_indexes[symbol] = int(row.split()[-2])
    sections_result = subprocess.run(
        ["readelf", "--wide", "--sections", executable.name],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=False,
        timeout=10.0,
    )
    assert sections_result.returncode == 0, sections_result.stderr
    section_flags: dict[int, str] = {}
    for row in sections_result.stdout.splitlines():
        match = re.match(
            r"\s*\[\s*(\d+)\]\s+\S+\s+\S+\s+"
            r"[0-9a-fA-F]+\s+[0-9a-fA-F]+\s+[0-9a-fA-F]+\s+"
            r"[0-9a-fA-F]+\s+(\S+)",
            row,
        )
        if match is not None:
            section_flags[int(match.group(1))] = match.group(2)
    gadget_flags = section_flags[
        section_indexes[PROBE._CONFINED_SYSCALL_GADGET_SYMBOL]
    ]
    assert "A" in gadget_flags and "X" in gadget_flags and "W" not in gadget_flags
    for symbol in (
        PROBE._CONFINED_KILL_FILTER_SYMBOL,
        PROBE._CONFINED_KILL_FPROG_SYMBOL,
    ):
        flags = section_flags[section_indexes[symbol]]
        assert "A" in flags and "W" not in flags and "X" not in flags

    segments_result = subprocess.run(
        ["readelf", "--wide", "--segments", executable.name],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=False,
        timeout=10.0,
    )
    assert segments_result.returncode == 0, segments_result.stderr
    load_segments: list[tuple[int, int, frozenset[str]]] = []
    for row in segments_result.stdout.splitlines():
        fields = row.split()
        if len(fields) >= 8 and fields[0] == "LOAD":
            virtual_address = int(fields[2], 16)
            memory_size = int(fields[5], 16)
            load_segments.append(
                (virtual_address, memory_size, frozenset(fields[6:-1]))
            )

    def segment_flags(symbol: str) -> frozenset[str]:
        address, size, _symbol_type = symbols[symbol]
        matches = [
            flags
            for start, extent, flags in load_segments
            if start <= address and address + size <= start + extent
        ]
        assert len(matches) == 1
        return matches[0]

    assert segment_flags(PROBE._CONFINED_SYSCALL_GADGET_SYMBOL) == frozenset(
        {"R", "E"}
    )
    assert segment_flags(PROBE._CONFINED_KILL_FILTER_SYMBOL) == frozenset({"R"})
    assert segment_flags(PROBE._CONFINED_KILL_FPROG_SYMBOL) == frozenset({"R"})


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc unavailable")
def test_trace_all_launcher_variant_is_strict_c_warning_clean() -> None:
    result = subprocess.run(
        [
            "gcc", "-x", "c", "-std=c11", "-Wall", "-Wextra",
            "-Werror", "-pedantic", "-O2",
            "-DCMODELS_F6_EXTERNAL_TRACER=1",
            "-DCMODELS_F6_TRACE_SYSCALLS=1",
            "-fsyntax-only", "-",
        ],
        input=PROBE._F6_SECCOMP_LAUNCHER_SOURCE,
        text=True,
        capture_output=True,
        check=False,
        timeout=10.0,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert result.stderr == ""


def test_compile_uses_one_immutable_image_for_gcc_and_both_artifacts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    commands: list[list[str]] = []

    def run(args: list[str], **_kwargs: object) -> SimpleNamespace:
        commands.append(args)
        if "-dumpfullversion" in args:
            return SimpleNamespace(returncode=0, stdout="13.3.0\n", stderr="")
        if "-dumpmachine" in args:
            return SimpleNamespace(
                returncode=0, stdout="x86_64-linux-gnu\n", stderr=""
            )
        output = args[args.index("-o") + 1]
        (tmp_path / output).write_bytes(b"executable")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(PROBE, "_run_compile_container", run)
    app, launcher, version, target = PROBE._compile_fixture(
        tmp_path,
        image_id=IMAGE,
        cc="gcc",
        docker_prefix=DOCKER_PREFIX,
        owner_token="f" * 32,
        work_deadline=PROBE.time.monotonic() + 5.0,
        cleanup_deadline=PROBE.time.monotonic() + 10.0,
    )

    assert app.read_bytes() == b"executable"
    assert launcher.read_bytes() == b"executable"
    assert version == "13.3.0"
    assert target == "x86_64-linux-gnu"
    assert len(commands) == 4
    assert all(command.count(IMAGE) == 1 for command in commands)
    build_commands = [command for command in commands if "-o" in command]
    assert len(build_commands) == 2
    assert all("--entrypoint" in command for command in commands)
    assert all("-DCMODELS_F6_TRACE_SYSCALLS=1" not in command for command in commands)

    commands.clear()
    PROBE._compile_fixture(
        tmp_path,
        image_id=IMAGE,
        cc="gcc",
        docker_prefix=DOCKER_PREFIX,
        owner_token="f" * 32,
        work_deadline=PROBE.time.monotonic() + 5.0,
        cleanup_deadline=PROBE.time.monotonic() + 10.0,
        trace_syscalls=True,
    )
    traced_builds = [command for command in commands if "-o" in command]
    app_build = next(
        command for command in traced_builds if "phase1d1_safe.c" in command
    )
    launcher_build = next(
        command for command in traced_builds if "f6_seccomp_launcher.c" in command
    )
    assert "-DCMODELS_F6_TRACE_SYSCALLS=1" not in app_build
    assert launcher_build.count("-DCMODELS_F6_TRACE_SYSCALLS=1") == 1

    commands.clear()
    PROBE._compile_fixture(
        tmp_path,
        image_id=IMAGE,
        cc="gcc",
        docker_prefix=DOCKER_PREFIX,
        owner_token="f" * 32,
        work_deadline=PROBE.time.monotonic() + 5.0,
        cleanup_deadline=PROBE.time.monotonic() + 10.0,
        confined=True,
    )
    confined_builds = [command for command in commands if "-o" in command]
    confined_app_build = next(
        command for command in confined_builds if "phase1d5_confined.c" in command
    )
    assert "phase1d1_safe.c" not in confined_app_build
    assert (tmp_path / "phase1d5_confined.c").read_text(
        encoding="ascii"
    ) == PROBE._CONFINED_APP_SOURCE

    commands.clear()
    with pytest.raises(ValueError, match="confined must be exactly bool"):
        PROBE._compile_fixture(
            tmp_path,
            image_id=IMAGE,
            cc="gcc",
            docker_prefix=DOCKER_PREFIX,
            owner_token="f" * 32,
            work_deadline=PROBE.time.monotonic() + 5.0,
            cleanup_deadline=PROBE.time.monotonic() + 10.0,
            confined=0,
        )
    assert commands == []


def test_run_probe_keeps_held_context_live_and_binds_all_digests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    held_context = _HeldContext()
    resolve_calls: list[str] = []
    trace_calls: list[tuple[Any, str, str]] = []

    monkeypatch.setattr(PROBE.platform, "system", lambda: "Linux")
    monkeypatch.setattr(PROBE.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(
        PROBE.duplex_probe,
        "_resolve_local_docker_authority",
        lambda _deadline: AUTHORITY,
    )
    monkeypatch.setattr(PROBE, "_canonical_docker_prefix", lambda _a: DOCKER_PREFIX)

    def resolve(image: str, _timeout: float, **_kwargs: object) -> str:
        resolve_calls.append(image)
        return IMAGE

    monkeypatch.setattr(PROBE.duplex_probe, "_resolve_container_image", resolve)

    def compile_fixture(
        directory: Path, **_kwargs: object
    ) -> tuple[Path, Path, str, str]:
        app = directory / "app"
        launcher = directory / "f6_seccomp_launcher"
        app.write_bytes(b"app")
        launcher.write_bytes(b"launcher")
        return app, launcher, "13.3.0", "x86_64-linux-gnu"

    monkeypatch.setattr(PROBE, "_compile_fixture", compile_fixture)

    system_bytes = tuple(
        f"image-object-{index}".encode("ascii")
        for index in range(1, len(POLICY.manifest.objects))
    )
    object_reader_calls: list[dict[str, Any]] = []

    def read_pinned_image_objects(**kwargs: Any) -> tuple[bytes, ...]:
        object_reader_calls.append(kwargs)
        return system_bytes

    monkeypatch.setattr(
        PROBE,
        "read_pinned_image_objects",
        read_pinned_image_objects,
    )

    def hash_executable(path: Path, **_kwargs: object) -> tuple[str, tuple[int]]:
        if path.name == "app":
            return APP_SHA, (1,)
        return LAUNCHER_SHA, (2,)

    monkeypatch.setattr(
        PROBE.duplex_probe, "_hash_private_executable", hash_executable
    )
    monkeypatch.setattr(
        PROBE,
        "hold_final_elf_manifest",
        lambda *_args, **_kwargs: held_context,
    )
    plan = _PlanContext(
        elf_sha256=APP_SHA,
        launcher_sha256=LAUNCHER_SHA,
        manifest_sha256=MANIFEST_SHA,
        plan_sha256=PLAN_SHA,
        caller_rip=STARTUP_POLICY.caller_rip,
        caller_call_rip=CALLER_CALL_RIP,
        wrapper_rip=WRAPPER_RIP,
        caller_return_rip=CALLER_RETURN_RIP,
        caller_call_byte_digest=CALLER_DIGEST,
        live_object_policy=POLICY,
        ordered_startup_policy=STARTUP_POLICY,
    )

    def make_plan(_held: Any, **kwargs: Any) -> _PlanContext:
        assert kwargs["live_object_policy"] is POLICY
        assert kwargs["ordered_startup_policy"] is STARTUP_POLICY
        assert kwargs["runtime_app_path"] == POLICY.root_path
        assert kwargs["max_steps"] == 1
        assert kwargs["max_attested_bytes"] == 4096
        assert kwargs["max_attested_instructions"] == 16
        assert plan.caller_rip == STARTUP_POLICY.caller_rip
        assert plan.caller_rip < plan.caller_call_rip < plan.caller_return_rip
        return plan

    monkeypatch.setattr(
        PROBE,
        "make_phase1d4_safe_fixture_live_object_policy",
        lambda: POLICY,
    )
    monkeypatch.setattr(
        PROBE,
        "make_phase1d5_safe_fixture_ordered_startup_policy",
        lambda: STARTUP_POLICY,
    )
    monkeypatch.setattr(PROBE, "make_live_parent_plan", make_plan)

    decoder_policy = _decoder_policy()
    live = _live_decoder_result(decoder_policy)
    decoder = object()
    decoder_prerequisite_calls: list[dict[str, Any]] = []

    def build_decoder_prerequisite(**kwargs: Any) -> tuple[Any, object]:
        decoder_prerequisite_calls.append(kwargs)
        return decoder_policy, decoder

    monkeypatch.setattr(
        PROBE,
        "_build_live_decoder_prerequisite",
        build_decoder_prerequisite,
    )

    def run_trace(value: Any, *, container_image: str, cc: str,
                  timeout: float,
                  docker_prefix: tuple[str, str, str],
                  decoder_policy: Any,
                  decoder: Any,
                  startup_syscall_calibration: bool) -> dict[str, Any]:
        assert held_context.active is True
        assert plan.active is True
        assert timeout > 0
        assert docker_prefix == DOCKER_PREFIX
        assert decoder_policy is not None
        assert decoder is not None
        assert startup_syscall_calibration is False
        trace_calls.append((value, container_image, cc))
        return live

    monkeypatch.setattr(PROBE, "_run_held_trace", run_trace)
    authority_checks: list[tuple[dict[str, Any], tuple[str, str, str]]] = []

    def check_authority(
        value: dict[str, Any], *, deadline: float,
        docker_prefix: tuple[str, str, str],
    ) -> None:
        assert deadline > PROBE.time.monotonic()
        authority_checks.append((value, docker_prefix))

    monkeypatch.setattr(
        PROBE.duplex_probe,
        "_assert_local_docker_authority_current",
        check_authority,
    )

    result = PROBE.run_probe(timeout=10.0)

    assert resolve_calls == [PROBE._DEFAULT_CONTAINER_IMAGE]
    assert len(object_reader_calls) == 1
    assert object_reader_calls[0]["expected_objects"] == tuple(
        POLICY.manifest.objects[1:]
    )
    assert object_reader_calls[0]["image_id"] == IMAGE
    assert object_reader_calls[0]["docker_prefix"] == DOCKER_PREFIX
    assert len(decoder_prerequisite_calls) == 1
    assert decoder_prerequisite_calls[0]["closure_object_bytes"] == (
        b"app",
        *system_bytes,
    )
    assert trace_calls == [(plan, IMAGE, "gcc")]
    assert authority_checks == [(AUTHORITY, DOCKER_PREFIX)]
    assert held_context.active is False
    assert plan.active is False
    assert plan.closed is True
    assert result["schema"] == (
        "forward-edge-f6-phase1d5d1-decoder-bind-capability-v5d1"
    )
    assert "candidate_graph_sha256" not in result
    assert "candidate_manifest_sha256" not in result
    assert "candidate_graph_complete" not in result
    assert result["candidate_indirect_targets_bound"] is False
    assert "candidate_graph_sha256" not in result["trace"]
    assert "candidate_manifest_sha256" not in result["trace"]
    assert "candidate_graph_complete" not in result["trace"]
    assert result["supported"] is True
    assert result["non_authoritative"] is True
    assert result["row_count"] == 1
    assert result["container_image"] == IMAGE
    assert result["docker_prefix"] == list(DOCKER_PREFIX)
    assert result["elf_type"] == "ET_EXEC"
    assert result["caller_symbol"] == "main"
    assert result["elf_sha256"] == APP_SHA
    assert result["launcher_sha256"] == LAUNCHER_SHA
    assert result["manifest_sha256"] == MANIFEST_SHA
    assert result["plan_sha256"] == PLAN_SHA
    assert result["live_object_policy_sha256"] == POLICY.policy_sha256
    assert result["ordered_startup_policy_sha256"] == (
        STARTUP_POLICY.policy_sha256
    )
    assert result["object_closure_sha256"] == POLICY.expected_closure_sha256
    assert result["kernel_policy_sha256"] == (
        POLICY.expected_kernel_policy_sha256
    )
    assert result["object_seal_sha256"] == OBJECT_SEAL_SHA
    assert result["held_object_count"] == 5
    assert result["object_map_count"] == 25
    assert result["writable_object_fd_count"] == 0
    assert result["load_bias_count"] == 5
    assert result["ordered_startup_count"] == 1
    assert result["main_entry_count"] == 1
    assert result["decoder_policy_sha256"] == decoder_policy.policy_sha256
    assert result["decoder_map_sha256"] == decoder_policy.decoder_map_sha256
    assert result["held_fd_decoder_bound"] is True
    assert result["observed_startup_site_targets_bound"] is True
    assert result["candidate_indirect_targets_bound"] is False
    assert result["runtime_indirect_site_count"] == 2
    assert result["gap_free_history"] is False
    assert result["verifier_authority"] is False
    assert result["rollout_authority"] is False
    assert result["trace"] is live


def test_parse_args_exposes_only_explicit_syscall_calibration() -> None:
    assert PROBE.parse_args([]).startup_syscall_calibration is False
    assert PROBE.parse_args([]).confined_pre_root_policy_calibration is False
    assert PROBE.parse_args([]).confined_runtime_relocation_calibration is False
    assert PROBE.parse_args([]).runtime_relocation_capture is False
    assert PROBE.parse_args([]).pre_root_history_capture is False
    assert PROBE.parse_args([]).compact_pre_root_history is False
    assert PROBE.parse_args([]).ordinary_plt_reachability_capture is False
    assert PROBE.parse_args([]).profile == "historical"
    assert PROBE.parse_args([
        "--startup-syscall-calibration", "--profile", "eager"
    ]).startup_syscall_calibration is True
    assert PROBE.parse_args([
        "--confined-pre-root-policy-calibration",
        "--profile",
        "confined-eager",
    ]).confined_pre_root_policy_calibration is True
    assert PROBE.parse_args(["--profile", "eager"]).profile == "eager"
    assert PROBE.parse_args([
        "--profile", "confined-eager"
    ]).profile == "confined-eager"
    assert PROBE.parse_args([
        "--runtime-relocation-capture", "--profile", "eager"
    ]).runtime_relocation_capture is True
    assert PROBE.parse_args([
        "--confined-runtime-relocation-calibration",
        "--profile",
        "confined-eager",
    ]).confined_runtime_relocation_calibration is True
    assert PROBE.parse_args([
        "--pre-root-history-capture", "--profile", "eager"
    ]).pre_root_history_capture is True
    assert PROBE.parse_args([
        "--pre-root-history-capture", "--compact-pre-root-history"
    ]).compact_pre_root_history is True
    assert PROBE.parse_args([
        "--ordinary-plt-reachability-capture"
    ]).ordinary_plt_reachability_capture is True


@pytest.mark.parametrize(
    ("pre_root", "dynamic_plt", "ordinary_plt", "pre_relocation", "expected"),
    (
        (False, False, False, False, PROBE._MAX_TIMEOUT_SECONDS),
        (
            False,
            True,
            False,
            False,
            PROBE._DYNAMIC_PLT_LIVE_TIMEOUT_SECONDS,
        ),
        (
            False,
            True,
            True,
            False,
            PROBE._ORDINARY_PLT_PROTECTION_LIVE_TIMEOUT_SECONDS,
        ),
        (
            True,
            False,
            False,
            False,
            PROBE._PRE_ROOT_HISTORY_MAX_TIMEOUT_SECONDS,
        ),
        (
            True,
            True,
            True,
            False,
            PROBE._PRE_ROOT_HISTORY_MAX_TIMEOUT_SECONDS,
        ),
        (
            False,
            True,
            True,
            True,
            600.0,
        ),
    ),
)
def test_held_trace_timeout_uses_largest_enabled_stage_budget(
    pre_root: bool,
    dynamic_plt: bool,
    ordinary_plt: bool,
    pre_relocation: bool,
    expected: float,
) -> None:
    assert PROBE._held_trace_timeout_cap(
        pre_root_history_capture=pre_root,
        dynamic_plt_live_capture=dynamic_plt,
        ordinary_plt_slot_protection_live_capture=ordinary_plt,
        pre_relocation_boundary_capture=pre_relocation,
    ) == expected


@pytest.mark.parametrize("selector", ("pre_root", "pre_relocation"))
def test_held_trace_timeout_rejects_type_confused_selector(
    selector: str,
) -> None:
    with pytest.raises(ValueError, match="exactly bool"):
        PROBE._held_trace_timeout_cap(
            pre_root_history_capture=(
                1 if selector == "pre_root" else False  # type: ignore[arg-type]
            ),
            dynamic_plt_live_capture=False,
            ordinary_plt_slot_protection_live_capture=False,
            pre_relocation_boundary_capture=(
                1 if selector == "pre_relocation" else False  # type: ignore[arg-type]
            ),
        )


def test_held_trace_timeout_accepts_scoped_asan_writer_override() -> None:
    assert PROBE._held_trace_timeout_cap(
        pre_root_history_capture=False,
        dynamic_plt_live_capture=True,
        ordinary_plt_slot_protection_live_capture=True,
        pre_relocation_boundary_capture=True,
        asan_writer_held_timeout=2400,
    ) == 2400.0


def test_asan_writer_phase_deadline_starts_full_scoped_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(PROBE.time, "monotonic", lambda: 100.0)

    assert PROBE._asan_writer_phase_deadlines(200.0, 230.0, None) == (
        200.0, 230.0,
    )
    assert PROBE._asan_writer_phase_deadlines(
        200.0, 230.0, 2400.0
    ) == (2500.0, 2505.0)
    assert PROBE._asan_writer_phase_deadlines(
        3000.0, 3030.0, 2400.0
    ) == (3000.0, 3030.0)


def test_asan_writer_phase_deadline_rejects_expired_outer_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(PROBE.time, "monotonic", lambda: 100.0)

    with pytest.raises(TimeoutError, match="malformed or expired"):
        PROBE._asan_writer_phase_deadlines(100.0, 130.0, 2400.0)


@pytest.mark.parametrize("timeout", (True, 0, 10801, float("nan")))
def test_held_trace_timeout_rejects_invalid_asan_writer_override(
    timeout: object,
) -> None:
    with pytest.raises(ValueError, match="ASan writer held timeout"):
        PROBE._held_trace_timeout_cap(
            pre_root_history_capture=False,
            dynamic_plt_live_capture=True,
            ordinary_plt_slot_protection_live_capture=True,
            pre_relocation_boundary_capture=True,
            asan_writer_held_timeout=timeout,  # type: ignore[arg-type]
        )


def test_confined_eager_selector_is_exact_additive_and_never_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    confined_policy = (
        PROBE.make_phase1d5_confined_eager_safe_fixture_live_object_policy()
    )
    confined_startup = (
        PROBE.make_phase1d5_confined_eager_safe_fixture_ordered_startup_policy()
    )
    monkeypatch.setattr(
        PROBE,
        "make_phase1d4_safe_fixture_live_object_policy",
        lambda: pytest.fail("confined selector fell back to historical policy"),
    )
    monkeypatch.setattr(
        PROBE,
        "make_phase1d5_eager_safe_fixture_live_object_policy",
        lambda: pytest.fail("confined selector fell back to eager policy"),
    )
    monkeypatch.setattr(
        PROBE,
        "make_phase1d5_confined_eager_safe_fixture_live_object_policy",
        lambda: calls.append("object") or confined_policy,
    )
    monkeypatch.setattr(
        PROBE,
        "make_phase1d5_confined_eager_safe_fixture_ordered_startup_policy",
        lambda: calls.append("startup") or confined_startup,
    )

    assert PROBE._load_profile_policies("confined-eager") == (
        confined_policy,
        confined_startup,
    )
    assert calls == ["object", "startup"]
    assert PROBE._profile_uses_eager_loader("confined-eager") is True
    assert PROBE._profile_uses_confined_fixture("confined-eager") is True
    assert PROBE._profile_uses_confined_fixture("eager") is False
    assert PROBE._profile_uses_confined_fixture("historical") is False

    for hostile in ("confined_eager", "CONFINED-EAGER", " confined-eager", True):
        with pytest.raises(ValueError, match="profile"):
            PROBE._profile_uses_confined_fixture(hostile)  # type: ignore[arg-type]


def test_confined_eager_compile_wrapper_selects_only_confined_source(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    selected: list[bool] = []

    def compile_fixture(
        directory: Path, **kwargs: Any
    ) -> tuple[Path, Path, str, str]:
        selected.append(kwargs["confined"])
        return (
            directory / "app",
            directory / "launcher",
            "13.3.0",
            "x86_64-linux-gnu",
        )

    monkeypatch.setattr(PROBE, "_compile_fixture", compile_fixture)
    common = {
        "image_id": IMAGE,
        "cc": "gcc",
        "docker_prefix": DOCKER_PREFIX,
        "owner_token": "f" * 32,
        "work_deadline": PROBE.time.monotonic() + 5.0,
        "cleanup_deadline": PROBE.time.monotonic() + 10.0,
    }
    for profile in ("historical", "eager", "confined-eager"):
        PROBE._compile_profile_fixture(tmp_path, profile=profile, **common)

    assert selected == [False, False, True]


def test_confined_eager_missing_calibration_pins_fail_before_docker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from strict_c_pipeline.src.verification import forward_edge_pre_root_syscall

    monkeypatch.setattr(
        forward_edge_pre_root_syscall,
        "load_phase1d5_confined_eager_pre_root_syscall_policy",
        lambda: (_ for _ in ()).throw(RuntimeError("fresh pins unavailable")),
        raising=False,
    )
    monkeypatch.setattr(PROBE.platform, "system", lambda: "Linux")
    monkeypatch.setattr(PROBE.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(
        PROBE.duplex_probe,
        "_resolve_local_docker_authority",
        lambda _deadline: pytest.fail("missing confined pins reached Docker"),
    )

    with pytest.raises(RuntimeError, match="fresh pins unavailable"):
        PROBE.run_probe(
            profile="confined-eager",
            startup_syscall_calibration=True,
        )


def test_confined_eager_diagnostic_calibration_reaches_docker_without_pins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        PROBE,
        "_load_profile_pre_root_syscall_policy",
        lambda _profile: pytest.fail("diagnostic loaded a committed policy"),
    )
    monkeypatch.setattr(PROBE.platform, "system", lambda: "Linux")
    monkeypatch.setattr(PROBE.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(
        PROBE.duplex_probe,
        "_resolve_local_docker_authority",
        lambda _deadline: (_ for _ in ()).throw(
            RuntimeError("diagnostic reached Docker without pins")
        ),
    )

    with pytest.raises(RuntimeError, match="reached Docker without pins"):
        PROBE.run_probe(
            profile="confined-eager",
            confined_pre_root_policy_calibration=True,
        )


@pytest.mark.parametrize(
    "kwargs",
    (
        {"confined_pre_root_policy_calibration": 1},
        {"confined_pre_root_policy_calibration": True},
        {
            "profile": "eager",
            "confined_pre_root_policy_calibration": True,
        },
        {
            "profile": "confined-eager",
            "confined_pre_root_policy_calibration": True,
            "startup_syscall_calibration": True,
        },
        {
            "profile": "confined-eager",
            "confined_pre_root_policy_calibration": True,
            "pre_root_history_capture": True,
        },
    ),
)
def test_confined_diagnostic_calibration_rejects_nonisolated_lanes_before_platform(
    monkeypatch: pytest.MonkeyPatch,
    kwargs: dict[str, Any],
) -> None:
    monkeypatch.setattr(
        PROBE.platform,
        "system",
        lambda: pytest.fail("invalid diagnostic lane reached platform access"),
    )

    with pytest.raises(ValueError, match="exactly bool|isolated"):
        PROBE.run_probe(**kwargs)


def test_confined_eager_rejects_pre_root_policy_fallback_before_docker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from strict_c_pipeline.src.verification import forward_edge_pre_root_syscall

    monkeypatch.setattr(
        forward_edge_pre_root_syscall,
        "load_phase1d5_confined_eager_pre_root_syscall_policy",
        PROBE.load_phase1d5_eager_pre_root_syscall_policy,
        raising=False,
    )
    monkeypatch.setattr(PROBE.platform, "system", lambda: "Linux")
    monkeypatch.setattr(PROBE.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(
        PROBE.duplex_probe,
        "_resolve_local_docker_authority",
        lambda _deadline: pytest.fail("cross-spliced policy reached Docker"),
    )

    with pytest.raises(RuntimeError, match="cross-spliced another lineage"):
        PROBE.run_probe(
            profile="confined-eager",
            startup_syscall_calibration=True,
        )


def test_confined_eager_canonicalizes_forged_exact_policy_before_docker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from strict_c_pipeline.src.verification import forward_edge_pre_root_syscall

    forged = PROBE.load_phase1d5_eager_pre_root_syscall_policy()
    live_policy, startup_policy = PROBE._load_profile_policies(
        "confined-eager"
    )
    forged_metadata = dict(forged.metadata)
    forged_metadata.update({
        "name": "phase1d5-confined-eager-pre-root-forged-v1",
        "elf_sha256": live_policy.manifest.objects[0].sha256,
        "image_sha256": live_policy.image_sha256,
        "kernel_policy_sha256": live_policy.expected_kernel_policy_sha256,
        "live_object_policy_sha256": live_policy.policy_sha256,
        "loader_policy_sha256": live_policy.loader_policy.digest(),
        "object_closure_sha256": live_policy.expected_closure_sha256,
        "object_manifest_sha256": live_policy.expected_closure_sha256,
        "ordered_startup_policy_sha256": startup_policy.policy_sha256,
    })
    object.__setattr__(forged, "metadata", MappingProxyType(forged_metadata))
    monkeypatch.setattr(
        forward_edge_pre_root_syscall,
        "load_phase1d5_confined_eager_pre_root_syscall_policy",
        lambda: forged,
        raising=False,
    )
    monkeypatch.setattr(PROBE.platform, "system", lambda: "Linux")
    monkeypatch.setattr(PROBE.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(
        PROBE.duplex_probe,
        "_resolve_local_docker_authority",
        lambda _deadline: pytest.fail("forged confined policy reached Docker"),
    )

    with pytest.raises(RuntimeError, match="failed canonical validation"):
        PROBE.run_probe(
            profile="confined-eager",
            startup_syscall_calibration=True,
        )


@pytest.mark.parametrize(
    "kwargs",
    (
        {"runtime_relocation_capture": True},
        {
            "runtime_relocation_capture": True,
            "startup_syscall_calibration": True,
            "profile": "eager",
        },
    ),
)
def test_runtime_relocation_capture_rejects_mixed_lanes_before_platform(
    monkeypatch: pytest.MonkeyPatch,
    kwargs: dict[str, Any],
) -> None:
    monkeypatch.setattr(
        PROBE.platform,
        "system",
        lambda: pytest.fail("mixed lane reached platform access"),
    )

    with pytest.raises(ValueError, match="separate exact bind-now decoder lane"):
        PROBE.run_probe(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    (
        {"confined_runtime_relocation_calibration": 1},
        {"confined_runtime_relocation_calibration": True},
        {
            "profile": "eager",
            "confined_runtime_relocation_calibration": True,
        },
        {
            "profile": "confined-eager",
            "confined_runtime_relocation_calibration": True,
            "runtime_relocation_capture": True,
        },
        {
            "profile": "confined-eager",
            "confined_runtime_relocation_calibration": True,
            "startup_syscall_calibration": True,
        },
    ),
)
def test_confined_runtime_calibration_rejects_nonisolated_lanes_before_platform(
    monkeypatch: pytest.MonkeyPatch,
    kwargs: dict[str, Any],
) -> None:
    monkeypatch.setattr(
        PROBE.platform,
        "system",
        lambda: pytest.fail("invalid relocation calibration reached platform"),
    )

    with pytest.raises(ValueError, match="exactly bool|isolated"):
        PROBE.run_probe(**kwargs)


def test_confined_runtime_calibration_reaches_platform_without_live_pins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(PROBE.platform, "system", lambda: "Linux")
    monkeypatch.setattr(PROBE.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(
        PROBE.duplex_probe,
        "_resolve_local_docker_authority",
        lambda _deadline: (_ for _ in ()).throw(
            RuntimeError("calibration reached Docker authority")
        ),
    )

    with pytest.raises(RuntimeError, match="reached Docker authority"):
        PROBE.run_probe(
            profile="confined-eager",
            confined_runtime_relocation_calibration=True,
        )


@pytest.mark.parametrize(
    "kwargs",
    (
        {"pre_root_history_capture": True},
        {
            "pre_root_history_capture": True,
            "startup_syscall_calibration": True,
            "runtime_relocation_capture": True,
            "profile": "eager",
        },
    ),
)
def test_pre_root_history_rejects_wrong_lane_before_platform(
    monkeypatch: pytest.MonkeyPatch,
    kwargs: dict[str, Any],
) -> None:
    monkeypatch.setattr(
        PROBE.platform,
        "system",
        lambda: pytest.fail("wrong history lane reached platform access"),
    )

    with pytest.raises(ValueError, match="lane"):
        PROBE.run_probe(**kwargs)


def test_confined_pre_root_history_uses_exact_committed_policy_before_docker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class PolicyReached(RuntimeError):
        pass

    monkeypatch.setattr(
        PROBE,
        "_load_profile_pre_root_syscall_policy",
        lambda profile: (_ for _ in ()).throw(
            PolicyReached(f"loaded {profile}")
        ),
    )
    monkeypatch.setattr(
        PROBE.platform,
        "system",
        lambda: "Linux",
    )
    monkeypatch.setattr(PROBE.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(
        PROBE.duplex_probe,
        "_resolve_local_docker_authority",
        lambda _deadline: pytest.fail("policy selection must precede Docker"),
    )

    with pytest.raises(PolicyReached, match="loaded confined-eager"):
        PROBE.run_probe(
            profile="confined-eager",
            startup_syscall_calibration=True,
            pre_root_history_capture=True,
        )


def test_confined_runtime_policy_lineage_names_pins_not_runtime_state() -> None:
    lineage = PROBE._confined_runtime_policy_lineage()
    pins = PROBE._runtime_relocation_profile("confined-eager")

    assert lineage == {
        "schema": "forward-edge-confined-runtime-policy-lineage-v1",
        "profile": "confined-eager",
        "d8i0_sha256": pins.d8i0_sha256,
        "d8i1_sha256": pins.d8i1_sha256,
        "d8i3a_sha256": pins.d8i3a_sha256,
        "relocation_count": pins.relocation_count,
        "reserved_pltgot_word_count": pins.reserved_pltgot_word_count,
        "control_target_policy_sha256": pins.control_target_policy_sha256,
        "reserved_pltgot_policy_sha256": pins.reserved_pltgot_policy_sha256,
        "runtime_state_reused": False,
        "lineage_sha256": lineage["lineage_sha256"],
    }
    assert isinstance(lineage["lineage_sha256"], str)
    assert len(lineage["lineage_sha256"]) == 64


@pytest.mark.parametrize(
    ("kwargs", "message"),
    (
        ({"allow_pre_root_registry_superset": 1}, "exactly bool"),
        ({"allow_pre_root_registry_superset": True}, "requires a return registry"),
    ),
)
def test_registry_superset_mode_is_explicit_and_return_scoped(
    monkeypatch: pytest.MonkeyPatch,
    kwargs: dict[str, Any],
    message: str,
) -> None:
    monkeypatch.setattr(
        PROBE.platform,
        "system",
        lambda: pytest.fail("invalid superset mode reached platform access"),
    )
    with pytest.raises(ValueError, match=message):
        PROBE.run_probe(**kwargs)


def test_runtime_relocation_policy_pins_reject_calibration_drift() -> None:
    state = object.__new__(PROBE.RuntimeRelocationState)
    object.__setattr__(
        state,
        "control_target_policy_sha256",
        PROBE._EXPECTED_RUNTIME_CONTROL_TARGET_POLICY_SHA256,
    )
    object.__setattr__(
        state,
        "reserved_pltgot_policy_sha256",
        PROBE._EXPECTED_RUNTIME_RESERVED_PLTGOT_POLICY_SHA256,
    )

    assert PROBE._require_runtime_relocation_policy_pins(state) is state
    assert PROBE._require_runtime_relocation_policy_pins(
        state,
        profile="confined-eager",
    ) is state

    object.__setattr__(state, "control_target_policy_sha256", "0" * 64)
    with pytest.raises(RuntimeError, match="exact eager pins"):
        PROBE._require_runtime_relocation_policy_pins(state)


def test_runtime_relocation_profiles_are_exact_and_lineage_separated() -> None:
    eager = PROBE._runtime_relocation_profile("eager")
    confined = PROBE._runtime_relocation_profile("confined-eager")

    assert eager.name == "eager"
    assert confined.name == "confined-eager"
    assert eager.d8i0_sha256 == PROBE._EXPECTED_EAGER_D8I0_SHA256
    assert eager.d8i1_sha256 == PROBE._EXPECTED_EAGER_D8I1_SHA256
    assert eager.d8i3a_sha256 == PROBE._EXPECTED_EAGER_D8I3A_SHA256
    assert confined.d8i0_sha256 == PROBE._EXPECTED_CONFINED_EAGER_D8I0_SHA256
    assert confined.d8i1_sha256 == PROBE._EXPECTED_CONFINED_EAGER_D8I1_SHA256
    assert confined.d8i3a_sha256 == PROBE._EXPECTED_CONFINED_EAGER_D8I3A_SHA256
    assert (eager.d8i0_sha256, eager.d8i1_sha256, eager.d8i3a_sha256) != (
        confined.d8i0_sha256,
        confined.d8i1_sha256,
        confined.d8i3a_sha256,
    )
    assert confined.control_target_policy_sha256 == (
        PROBE._EXPECTED_CONFINED_RUNTIME_CONTROL_TARGET_POLICY_SHA256
    )
    assert confined.reserved_pltgot_policy_sha256 == (
        PROBE._EXPECTED_CONFINED_RUNTIME_RESERVED_PLTGOT_POLICY_SHA256
    )
    for hostile in ("historical", "CONFINED-EAGER", " confined-eager", True):
        with pytest.raises(ValueError, match="profile"):
            PROBE._runtime_relocation_profile(hostile)  # type: ignore[arg-type]


def test_pinned_confined_runtime_capture_reaches_docker_authority(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(PROBE.platform, "system", lambda: "Linux")
    monkeypatch.setattr(PROBE.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(
        PROBE.duplex_probe,
        "_resolve_local_docker_authority",
        lambda _deadline: (_ for _ in ()).throw(
            RuntimeError("pinned confined capture reached Docker authority")
        ),
    )

    with pytest.raises(RuntimeError, match="reached Docker authority"):
        PROBE.run_probe(
            profile="confined-eager",
            runtime_relocation_capture=True,
        )


def test_runtime_resolver_capture_requires_isolated_confined_lane() -> None:
    with pytest.raises(ValueError, match="exactly bool"):
        PROBE.run_probe(
            profile="confined-eager",
            runtime_resolver_candidate_capture=1,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="isolated confined-eager"):
        PROBE.run_probe(
            profile="eager",
            runtime_resolver_candidate_capture=True,
        )
    with pytest.raises(ValueError, match="isolated confined-eager"):
        PROBE.run_probe(
            profile="confined-eager",
            runtime_relocation_capture=True,
            runtime_resolver_candidate_capture=True,
        )


def test_run_probe_rejects_unknown_profile_before_platform_access(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        PROBE.platform,
        "system",
        lambda: pytest.fail("unknown profile reached platform access"),
    )

    with pytest.raises(ValueError, match="profile"):
        PROBE.run_probe(profile="EAGER")


@pytest.mark.parametrize(
    "drift",
    (
        "missing_record",
        "wrong_environment",
        "unbound_environment",
        "false_eager",
    ),
)
def test_live_result_requires_exact_eager_environment_lineage(drift: str) -> None:
    result = _eager_live_result()
    if drift == "missing_record":
        del result["app_exec_record_sha256"]
    elif drift == "wrong_environment":
        result["environment_sha256"] = "0" * 64
    elif drift == "unbound_environment":
        result["environment_snapshot_bound"] = False
    else:
        result["eager_binding_requested"] = False

    with pytest.raises(RuntimeError, match="environment|app_exec"):
        PROBE._require_live_result(
            result,
            image_id=IMAGE,
            authority=AUTHORITY,
            docker_prefix=DOCKER_PREFIX,
            elf_sha256=APP_SHA,
            launcher_sha256=LAUNCHER_SHA,
            plan_sha256=PLAN_SHA,
            caller_call_rip=CALLER_CALL_RIP,
            wrapper_rip=WRAPPER_RIP,
            caller_return_rip=CALLER_RETURN_RIP,
            caller_call_byte_digest=CALLER_DIGEST,
            live_object_policy=EAGER_POLICY,
            ordered_startup_policy=EAGER_STARTUP_POLICY,
        )


def test_live_result_rejects_coordinated_loader_profile_cross_splice() -> None:
    result = _eager_live_result()
    result["ordered_startup_policy_sha256"] = STARTUP_POLICY.policy_sha256

    with pytest.raises(RuntimeError, match="loader profile.*cross-spliced"):
        PROBE._require_live_result(
            result,
            image_id=IMAGE,
            authority=AUTHORITY,
            docker_prefix=DOCKER_PREFIX,
            elf_sha256=APP_SHA,
            launcher_sha256=LAUNCHER_SHA,
            plan_sha256=PLAN_SHA,
            caller_call_rip=CALLER_CALL_RIP,
            wrapper_rip=WRAPPER_RIP,
            caller_return_rip=CALLER_RETURN_RIP,
            caller_call_byte_digest=CALLER_DIGEST,
            live_object_policy=EAGER_POLICY,
            ordered_startup_policy=STARTUP_POLICY,
        )


def test_calibration_policy_load_fails_before_docker_or_compile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(PROBE.platform, "system", lambda: "Linux")
    monkeypatch.setattr(PROBE.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(
        PROBE,
        "load_phase1d5_pre_root_syscall_policy",
        lambda: (_ for _ in ()).throw(RuntimeError("policy unavailable")),
    )
    monkeypatch.setattr(
        PROBE.duplex_probe,
        "_resolve_local_docker_authority",
        lambda _deadline: pytest.fail("policy failure reached Docker"),
    )
    monkeypatch.setattr(
        PROBE,
        "_compile_fixture",
        lambda *_args, **_kwargs: pytest.fail("policy failure reached compilation"),
    )

    with pytest.raises(RuntimeError, match="policy unavailable"):
        PROBE.run_probe(timeout=10.0, startup_syscall_calibration=True)


def test_run_probe_rejects_image_outside_exact_live_object_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(PROBE.platform, "system", lambda: "Linux")
    monkeypatch.setattr(PROBE.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(
        PROBE,
        "make_phase1d4_safe_fixture_live_object_policy",
        lambda: POLICY,
    )
    monkeypatch.setattr(
        PROBE.duplex_probe,
        "_resolve_local_docker_authority",
        lambda _deadline: AUTHORITY,
    )
    monkeypatch.setattr(PROBE, "_canonical_docker_prefix", lambda _a: DOCKER_PREFIX)
    monkeypatch.setattr(
        PROBE.duplex_probe,
        "_resolve_container_image",
        lambda *_args, **_kwargs: "sha256:" + "0" * 64,
    )
    monkeypatch.setattr(
        PROBE,
        "_compile_fixture",
        lambda *_args, **_kwargs: pytest.fail("image drift reached compilation"),
    )

    with pytest.raises(PROBE.ProbeUnsupported, match="pinned policies"):
        PROBE.run_probe(timeout=10.0)


def test_run_probe_rejects_compiled_app_outside_exact_object_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(PROBE.platform, "system", lambda: "Linux")
    monkeypatch.setattr(PROBE.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(
        PROBE,
        "make_phase1d4_safe_fixture_live_object_policy",
        lambda: POLICY,
    )
    monkeypatch.setattr(
        PROBE.duplex_probe,
        "_resolve_local_docker_authority",
        lambda _deadline: AUTHORITY,
    )
    monkeypatch.setattr(PROBE, "_canonical_docker_prefix", lambda _a: DOCKER_PREFIX)
    monkeypatch.setattr(
        PROBE.duplex_probe,
        "_resolve_container_image",
        lambda *_args, **_kwargs: IMAGE,
    )

    def compile_fixture(
        directory: Path, **_kwargs: object
    ) -> tuple[Path, Path, str, str]:
        app = directory / "app"
        launcher = directory / "f6_seccomp_launcher"
        app.write_bytes(b"app")
        launcher.write_bytes(b"launcher")
        return app, launcher, "13.3.0", "x86_64-linux-gnu"

    monkeypatch.setattr(PROBE, "_compile_fixture", compile_fixture)
    monkeypatch.setattr(
        PROBE.duplex_probe,
        "_hash_private_executable",
        lambda path, **_kwargs: (
            ("0" * 64, (1,))
            if path.name == "app"
            else (LAUNCHER_SHA, (2,))
        ),
    )
    monkeypatch.setattr(
        PROBE,
        "hold_final_elf_manifest",
        lambda *_args, **_kwargs: pytest.fail("app drift reached manifest hold"),
    )

    with pytest.raises(RuntimeError, match="compiled ET_EXEC differs"):
        PROBE.run_probe(timeout=10.0)


def test_live_result_rejects_unminted_policy_type() -> None:
    with pytest.raises(RuntimeError, match="wrong type"):
        PROBE._require_live_result(
            _live_result(),
            image_id=IMAGE,
            authority=AUTHORITY,
            docker_prefix=DOCKER_PREFIX,
            elf_sha256=APP_SHA,
            launcher_sha256=LAUNCHER_SHA,
            plan_sha256=PLAN_SHA,
            caller_call_rip=CALLER_CALL_RIP,
            wrapper_rip=WRAPPER_RIP,
            caller_return_rip=CALLER_RETURN_RIP,
            caller_call_byte_digest=CALLER_DIGEST,
            live_object_policy=object(),  # type: ignore[arg-type]
            ordered_startup_policy=STARTUP_POLICY,
        )


def _require_v5d1(result: dict[str, Any], decoder_policy: Any) -> None:
    PROBE._require_live_result(
        result,
        image_id=IMAGE,
        authority=AUTHORITY,
        docker_prefix=DOCKER_PREFIX,
        elf_sha256=APP_SHA,
        launcher_sha256=LAUNCHER_SHA,
        plan_sha256=PLAN_SHA,
        caller_call_rip=CALLER_CALL_RIP,
        wrapper_rip=WRAPPER_RIP,
        caller_return_rip=CALLER_RETURN_RIP,
        caller_call_byte_digest=CALLER_DIGEST,
        live_object_policy=POLICY,
        ordered_startup_policy=STARTUP_POLICY,
        decoder_policy=decoder_policy,
    )


def test_live_v5d1_result_binds_root_startup_and_canonical_decoder_seal() -> None:
    decoder_policy = _decoder_policy()

    _require_v5d1(_live_decoder_result(decoder_policy), decoder_policy)


def _live_calibration_result(decoder_policy: Any) -> dict[str, Any]:
    result = _live_decoder_result(decoder_policy)
    target_entry_rip = 0x515F41
    planned_object = POLICY.manifest.objects[0]
    segment = planned_object.executable_segments[0]
    pre_root_rows = [{
        "ordinal": ordinal,
        "object_index": 0,
        "object_path": planned_object.canonical_path,
        "object_sha256": planned_object.sha256,
        "syscall_instruction_file_offset": segment.file_offset,
        "syscall_instruction_virtual_address": segment.virtual_address,
        "post_instruction_virtual_address": segment.virtual_address + 2,
        "syscall_number": 9,
        "expected_errno": None,
        "return_class": "success",
    } for ordinal in range(197)]
    root_to_protected_rows: list[dict[str, Any]] = []
    calibration = {
        "schema": "forward-edge-startup-syscall-calibration-v2",
        "backend": (
            "linux-ptrace-pre-root-and-zero-phase-syscalls-x86_64-v2"
        ),
        "pre_root_returning_syscall_count": 197,
        "root_to_protected_returning_syscall_count": 0,
        "root_marker": {
            "tid": 17,
            "rip": STARTUP_POLICY.root_entry_rip,
            "rsp": 0xA008,
            "ssp": 0xB000,
        },
        "protected_start_marker": {
            "tid": 17,
            "rip": target_entry_rip,
            "rsp": 0x7FF8,
            "ssp": 0x8FF8,
        },
        "protected_clear_marker": {
            "tid": 17,
            "rip": STARTUP_POLICY.root_return_rip,
            "rsp": 0x8000,
            "ssp": 0x9000,
        },
        "trace_tag": 0x0D8E,
        "audit_arch": 0xC000003E,
        "ptrace_options": 0x1000FF,
        "outer_seccomp_profile": (
            "docker-unconfined+self-installed-allow-all-v1"
        ),
        "trace_visibility_complete": True,
        "raw_transcript_sha256": "a" * 64,
        "phase_contract_sha256": "b" * 64,
        "pre_root_normalized_sequence_sha256": PROBE.hashlib.sha256(
            json.dumps(
                pre_root_rows,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
            ).encode("ascii")
        ).hexdigest(),
        "root_to_protected_normalized_sequence_sha256": (
            PROBE.hashlib.sha256(b"[]").hexdigest()
        ),
        "root_to_protected_zero_syscall_observation_sha256": "c" * 64,
        "pre_root_normalized_rows": pre_root_rows,
        "root_to_protected_normalized_rows": root_to_protected_rows,
        "pre_root_normalized_syscall_sites_bound": True,
        "root_to_protected_zero_syscall_observed": True,
        "root_to_protected_zero_syscall_phase_bound": False,
        "current_run_pre_root_policy_match_bound": False,
        "expected_pre_root_policy_loaded": False,
        "matches_expected_pre_root_policy": False,
        "block_start_sites_bound": False,
        "endpoint_object_seals_match": True,
        "protected_no_syscall_window_live_observed": True,
        "complete_decoder_graph": False,
        "live_collector_provenance_bound": False,
        "gap_free_history": False,
        "confinement_complete": False,
        "non_authoritative": True,
        "verifier_authority": False,
        "rollout_authority": False,
    }
    phase_contract = {
        "audit_arch": 0xC000003E,
        "candidate_seccomp_filters": 2,
        "elf_sha256": APP_SHA,
        "launcher_sha256": LAUNCHER_SHA,
        "object_policy_sha256": POLICY.policy_sha256,
        "ordered_startup_policy_sha256": STARTUP_POLICY.policy_sha256,
        "outer_seccomp_profile": (
            "docker-unconfined+self-installed-allow-all-v1"
        ),
        "phase_fsm": "pre-before-root-post-before-protected-v1",
        "plan_sha256": PLAN_SHA,
        "pre_root_normalized_sequence_sha256": (
            calibration["pre_root_normalized_sequence_sha256"]
        ),
        "pre_root_returning_syscall_count": 197,
        "protected_clear_marker": calibration["protected_clear_marker"],
        "protected_start_marker": calibration["protected_start_marker"],
        "ptrace_options": 0x1000FF,
        "root_marker": calibration["root_marker"],
        "root_to_protected_normalized_sequence_sha256": (
            calibration["root_to_protected_normalized_sequence_sha256"]
        ),
        "root_to_protected_returning_syscall_count": 0,
        "supervisor_seccomp_filters": 1,
        "trace_tag": 0x0D8E,
        "trace_visibility_complete": True,
    }
    phase_digest = PROBE.hashlib.sha256(
        b"c-models-startup-syscall-phase-observation-v2\0"
        + json.dumps(
            phase_contract,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")
    ).hexdigest()
    calibration["phase_contract_sha256"] = phase_digest
    calibration["root_to_protected_zero_syscall_observation_sha256"] = (
        PROBE.hashlib.sha256(
            b"c-models-root-to-protected-zero-syscall-observation-v1\0"
            + phase_digest.encode("ascii")
        ).hexdigest()
    )
    result["startup_syscall_calibration"] = calibration
    return result


def test_live_calibration_result_is_bound_at_report_boundary() -> None:
    decoder_policy = _decoder_policy()
    result = _live_calibration_result(decoder_policy)
    arguments = {
        "image_id": IMAGE,
        "authority": AUTHORITY,
        "docker_prefix": DOCKER_PREFIX,
        "elf_sha256": APP_SHA,
        "launcher_sha256": LAUNCHER_SHA,
        "plan_sha256": PLAN_SHA,
        "caller_call_rip": CALLER_CALL_RIP,
        "wrapper_rip": WRAPPER_RIP,
        "caller_return_rip": CALLER_RETURN_RIP,
        "caller_call_byte_digest": CALLER_DIGEST,
        "live_object_policy": POLICY,
        "ordered_startup_policy": STARTUP_POLICY,
        "decoder_policy": decoder_policy,
        "startup_syscall_calibration": True,
        "target_entry_rip": 0x515F41,
        "root_return_rip": STARTUP_POLICY.root_return_rip,
    }

    PROBE._require_live_result(result, **arguments)

    for field, message in (
        ("pre_root_return_word_capture", "unrequested return words"),
        ("pre_root_return_register_capture", "unrequested return registers"),
        ("pre_root_r13_evolution_capture", "unrequested R13 evolution"),
    ):
        malformed = _live_calibration_result(decoder_policy)
        malformed[field] = {}
        with pytest.raises(RuntimeError, match=message):
            PROBE._require_live_result(malformed, **arguments)

    with pytest.raises(RuntimeError, match="calibration evidence"):
        PROBE._require_live_result(
            result,
            **{**arguments, "expected_pre_root_count": 196},
        )

    for field, forged in (
        ("trace_visibility_complete", False),
        ("raw_transcript_sha256", "A" * 64),
        ("pre_root_normalized_sequence_sha256", "0" * 64),
        ("pre_root_returning_syscall_count", 196),
        ("root_to_protected_returning_syscall_count", 1),
        ("root_to_protected_zero_syscall_phase_bound", True),
        ("current_run_pre_root_policy_match_bound", True),
    ):
        malformed = _live_calibration_result(decoder_policy)
        malformed["startup_syscall_calibration"][field] = forged
        with pytest.raises(RuntimeError, match="calibration evidence"):
            PROBE._require_live_result(malformed, **arguments)

    for field in (
        "phase_contract_sha256",
        "root_to_protected_zero_syscall_observation_sha256",
    ):
        malformed = _live_calibration_result(decoder_policy)
        malformed["startup_syscall_calibration"][field] = "0" * 64
        with pytest.raises(RuntimeError, match="phase contract"):
            PROBE._require_live_result(malformed, **arguments)

    malformed = _live_calibration_result(decoder_policy)
    malformed["startup_syscall_calibration"][
        "root_to_protected_normalized_rows"
    ] = [dict(malformed["startup_syscall_calibration"][
        "pre_root_normalized_rows"
    ][0])]
    with pytest.raises(RuntimeError, match="calibration evidence"):
        PROBE._require_live_result(malformed, **arguments)

    malformed = _live_calibration_result(decoder_policy)
    malformed["startup_syscall_calibration"]["protected_start_marker"][
        "rip"
    ] += 1
    with pytest.raises(RuntimeError, match="calibration markers"):
        PROBE._require_live_result(malformed, **arguments)


def test_unbound_confined_calibration_result_cannot_claim_policy_or_authority() -> None:
    decoder_policy = _decoder_policy()
    live = _live_calibration_result(decoder_policy)
    result = {
        "non_authoritative": True,
        "complete_decoder_graph": False,
        "gap_free_history": False,
        "confinement_complete": False,
        "verifier_authority": False,
        "rollout_authority": False,
    }

    PROBE._attach_startup_syscall_calibration(
        result,
        live,
        policy=None,
        policy_match_sha256=None,
        require_policy_match=False,
    )

    assert result["startup_syscall_calibration"] is live[
        "startup_syscall_calibration"
    ]
    assert result["calibration_only"] is True
    assert result["pre_root_syscall_policy_loaded_before_trace"] is False
    assert result["pre_root_syscall_policy_matches_observation"] is False
    assert "pre_root_syscall_policy_sha256" not in result
    assert "pre_root_syscall_policy_match_sha256" not in result

    for field in (
        "expected_pre_root_policy_loaded",
        "matches_expected_pre_root_policy",
        "current_run_pre_root_policy_match_bound",
        "complete_decoder_graph",
        "live_collector_provenance_bound",
        "gap_free_history",
        "confinement_complete",
        "verifier_authority",
        "rollout_authority",
    ):
        malformed_live = _live_calibration_result(decoder_policy)
        malformed_live["startup_syscall_calibration"][field] = True
        with pytest.raises(RuntimeError, match="authority boundary"):
            PROBE._attach_startup_syscall_calibration(
                dict(result),
                malformed_live,
                policy=None,
                policy_match_sha256=None,
                require_policy_match=False,
            )

    with pytest.raises(RuntimeError, match="policy authority"):
        PROBE._attach_startup_syscall_calibration(
            dict(result),
            live,
            policy=PROBE.load_phase1d5_pre_root_syscall_policy(),
            policy_match_sha256="a" * 64,
            require_policy_match=False,
        )


def test_live_pre_root_history_result_stays_exact_and_non_authoritative() -> None:
    decoder_policy = _decoder_policy()
    result = _live_calibration_result(decoder_policy)
    rows = [
        {
            "before": {"file_offset": 0xD9360, "object_index": 0},
            "ordinal": 0,
            "repeat_count": 200_000,
            "stop_class": "counted_loop",
            "trap_code": 4,
        },
        {
            "before": {"file_offset": 0xD0798, "object_index": 0},
            "ordinal": 1,
            "repeat_count": 200_000,
            "stop_class": "counted_loop",
            "trap_code": 4,
        },
        {
            "before": {"file_offset": 0xD07D0, "object_index": 0},
            "ordinal": 2,
            "repeat_count": 100_000,
            "stop_class": "counted_loop",
            "trap_code": 2,
        },
        {
            "before": {"file_offset": 0xA651, "object_index": 1},
            "ordinal": 3,
            "repeat_count": 400_000,
            "stop_class": "counted_cycle",
            "trap_code": 2,
        },
        {
            "ordinal": 4,
            "repeat_count": 1,
            "stop_class": "root",
            "trap_code": 4,
        },
    ]
    history = {
        "backend": "linux-ptrace-pre-root-singleblock-x86_64-v1",
        "block_start_sites_bound": True,
        "branch_transitions_decoded": False,
        "branch_transitions_observed": True,
        "confinement_complete": False,
        "counted_cycle_count": 1,
        "counted_cycle_site_count": 1,
        "counted_cycle_transition_count": 400_000,
        "counted_iteration_count": 500_000,
        "counted_loop_count": 3,
        "counted_loop_site_count": 3,
        "gap_free_history": False,
        "live_collector_provenance_bound": False,
        "non_authoritative": True,
        "normalized_rows": rows,
        "normalized_sequence_sha256": PROBE.hashlib.sha256(
            json.dumps(
                rows,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
            ).encode("ascii")
        ).hexdigest(),
        "raw_transcript_sha256": "8" * 64,
        "register_restore_candidate_count": 2,
        "rollout_authority": False,
        "row_count": len(rows),
        "schema": "forward-edge-pre-root-history-capture-v1",
        "ssp_activation_count": 1,
        "ssp_history_observed": True,
        "syscall_stop_count": 197,
        "transform_aware_rsp_history_bound": False,
        "verifier_authority": False,
    }
    result["pre_root_history_capture"] = history
    arguments = {
        "image_id": IMAGE,
        "authority": AUTHORITY,
        "docker_prefix": DOCKER_PREFIX,
        "elf_sha256": APP_SHA,
        "launcher_sha256": LAUNCHER_SHA,
        "plan_sha256": PLAN_SHA,
        "caller_call_rip": CALLER_CALL_RIP,
        "wrapper_rip": WRAPPER_RIP,
        "caller_return_rip": CALLER_RETURN_RIP,
        "caller_call_byte_digest": CALLER_DIGEST,
        "live_object_policy": POLICY,
        "ordered_startup_policy": STARTUP_POLICY,
        "decoder_policy": decoder_policy,
        "startup_syscall_calibration": True,
        "pre_root_history_capture": True,
        "target_entry_rip": 0x515F41,
        "root_return_rip": STARTUP_POLICY.root_return_rip,
    }

    PROBE._require_live_result(result, **arguments)

    no_cycle_rows = [
        dict(row) for row in rows if row["stop_class"] != "counted_cycle"
    ]
    no_cycle_rows[-1]["ordinal"] = len(no_cycle_rows) - 1
    no_cycle_history = dict(history)
    no_cycle_history.update({
        "counted_cycle_count": 0,
        "counted_cycle_site_count": 0,
        "counted_cycle_transition_count": 0,
        "normalized_rows": no_cycle_rows,
        "normalized_sequence_sha256": PROBE.hashlib.sha256(
            json.dumps(
                no_cycle_rows,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
            ).encode("ascii")
        ).hexdigest(),
        "row_count": len(no_cycle_rows),
    })
    no_cycle_result = _live_calibration_result(decoder_policy)
    no_cycle_result["pre_root_history_capture"] = no_cycle_history
    PROBE._require_live_result(no_cycle_result, **arguments)

    for field, forged in (
        ("counted_loop_count", 1),
        ("counted_loop_site_count", 1),
        ("counted_cycle_count", 0),
        ("counted_cycle_site_count", 0),
        ("counted_cycle_transition_count", 1),
        ("counted_iteration_count", 2),
        ("gap_free_history", True),
        ("transform_aware_rsp_history_bound", True),
        ("verifier_authority", True),
    ):
        malformed = _live_calibration_result(decoder_policy)
        malformed_history = dict(history)
        malformed_history[field] = forged
        malformed["pre_root_history_capture"] = malformed_history
        with pytest.raises(RuntimeError, match="pre-root history evidence"):
            PROBE._require_live_result(malformed, **arguments)

    malformed = _live_calibration_result(decoder_policy)
    forged_rows = [dict(row) for row in rows]
    forged_rows[1]["repeat_count"] += 1
    malformed_history = dict(history)
    malformed_history["normalized_rows"] = forged_rows
    malformed_history["normalized_sequence_sha256"] = PROBE.hashlib.sha256(
        json.dumps(
            forged_rows,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")
    ).hexdigest()
    malformed["pre_root_history_capture"] = malformed_history
    with pytest.raises(RuntimeError, match="pre-root history evidence"):
        PROBE._require_live_result(malformed, **arguments)


@pytest.mark.parametrize(
    "drift",
    (
        "root_tid",
        "root_bias",
        "unbound_root_rbp",
        "valid_root_rsp_forgery",
        "valid_root_ssp_forgery",
        "root_object_seal",
        "decoder_seal_digest",
        "seal_snapshot_pid",
        "seal_runtime_span",
        "missing_seal_evidence",
        "candidate_binding_claim",
        "candidate_graph_digest",
        "missing_startup_binding_claim",
    ),
)
def test_live_v5d1_result_rejects_unbound_or_forged_decoder_evidence(
    drift: str,
) -> None:
    decoder_policy = _decoder_policy()
    result = _live_decoder_result(decoder_policy)
    if drift == "root_tid":
        result["decoder_root_entry"]["tid"] = 18
    elif drift == "root_bias":
        result["decoder_root_entry"]["libc_load_bias"] += 0x1000
    elif drift == "unbound_root_rbp":
        result["decoder_root_entry"]["rbp"] = 0x1234
    elif drift == "valid_root_rsp_forgery":
        result["decoder_root_entry"]["rsp"] += 0x10
    elif drift == "valid_root_ssp_forgery":
        result["decoder_root_entry"]["ssp"] += 8
    elif drift == "root_object_seal":
        result["decoder_root_object_seal_sha256"] = "7" * 64
    elif drift == "decoder_seal_digest":
        result["decoder_seal_sha256"] = "8" * 64
    elif drift == "seal_snapshot_pid":
        result["decoder_seal_evidence"]["snapshot_pid"] = 18
    elif drift == "seal_runtime_span":
        result["decoder_seal_evidence"]["runtime_spans"][0][
            "runtime_start"
        ] += 1
    elif drift == "missing_seal_evidence":
        del result["decoder_seal_evidence"]
    elif drift == "candidate_binding_claim":
        result["candidate_indirect_targets_bound"] = True
    elif drift == "candidate_graph_digest":
        result["candidate_graph_sha256"] = "9" * 64
    else:
        result["observed_startup_site_targets_bound"] = False

    with pytest.raises(RuntimeError, match="held trace"):
        _require_v5d1(result, decoder_policy)


@pytest.mark.parametrize(
    ("changed", "message"),
    (
        ({"non_authoritative": False}, "claimed authority"),
        ({"schema": "stale"}, "schema"),
        ({"backend": "stale"}, "backend"),
        ({"supported": False}, "supported"),
        ({"supported": 1}, "supported"),
        ({"execution_lane": "host"}, "execution_lane"),
        ({"branch_count": 0}, "branch_count"),
        ({"branch_count": True}, "branch_count"),
        ({"outer_call_count": 0}, "outer_call_count"),
        ({"trusted_call_count": 0}, "trusted_call_count"),
        ({"call_count": 1}, "call_count"),
        ({"return_count": 0}, "return_count"),
        ({"step_count": 0}, "step_count"),
        ({"container_image": "sha256:" + "0" * 64}, "another immutable"),
        ({"docker_authority": {"local": False}}, "another Docker"),
        ({"docker_prefix": ["/tmp/docker", "--host", "unix:///run/docker.sock"]},
         "another Docker client"),
        ({"elf_sha256": "0" * 64}, "elf_sha256"),
        ({"launcher_sha256": "0" * 64}, "launcher_sha256"),
        ({"plan_sha256": "0" * 64}, "plan_sha256"),
        ({"live_object_policy_sha256": "0" * 64},
         "live_object_policy_sha256"),
        ({"object_closure_sha256": "0" * 64}, "object_closure_sha256"),
        ({"kernel_policy_sha256": "0" * 64}, "kernel_policy_sha256"),
        ({"object_seal_sha256": "0" * 63}, "object_seal_sha256"),
        ({"held_object_count": 4}, "held_object_count"),
        ({"object_map_count": 24}, "object_map_count"),
        ({"writable_object_fd_count": 1}, "writable_object_fd_count"),
        ({"load_bias_count": 4}, "load_bias_count"),
        ({"ordered_startup_policy_sha256": "0" * 64},
         "ordered_startup_policy_sha256"),
        ({"ordered_startup_count": 0}, "ordered_startup_count"),
        ({"main_entry_count": 0}, "main_entry_count"),
        ({"ordered_startup_evidence": {}}, "ordered-startup evidence"),
        ({"credential_evidence": None}, "credential boundary"),
        ({"credential_evidence": {}}, "credential boundary"),
        ({"outer_call_evidence": {}}, "outer CALL transition"),
        ({"verdict": {"clear": False}}, "exact safe clear"),
        ({"cleanup_evidence": {"pidfd_kill_used": False}}, "cleanup"),
    ),
)
def test_live_result_rejects_authority_or_binding_drift(
    changed: dict[str, Any], message: str
) -> None:
    result = _live_result()
    result.update(changed)

    with pytest.raises(RuntimeError, match=message):
        PROBE._require_live_result(
            result,
            image_id=IMAGE,
            authority=AUTHORITY,
            docker_prefix=DOCKER_PREFIX,
            elf_sha256=APP_SHA,
            launcher_sha256=LAUNCHER_SHA,
            plan_sha256=PLAN_SHA,
            caller_call_rip=CALLER_CALL_RIP,
            wrapper_rip=WRAPPER_RIP,
            caller_return_rip=CALLER_RETURN_RIP,
            caller_call_byte_digest=CALLER_DIGEST,
            live_object_policy=POLICY,
            ordered_startup_policy=STARTUP_POLICY,
        )


@pytest.mark.parametrize("drift", ("candidate_cap", "filter_delta"))
def test_live_result_rejects_credential_profile_drift(drift: str) -> None:
    evidence = _credential_evidence()
    if drift == "candidate_cap":
        evidence["candidate"]["cap_effective"] = 1
    else:
        evidence["candidate"]["seccomp_filters"] = 3
    result = _live_result(evidence)

    with pytest.raises(RuntimeError, match="credential profiles"):
        PROBE._require_live_result(
            result,
            image_id=IMAGE,
            authority=AUTHORITY,
            docker_prefix=DOCKER_PREFIX,
            elf_sha256=APP_SHA,
            launcher_sha256=LAUNCHER_SHA,
            plan_sha256=PLAN_SHA,
            caller_call_rip=CALLER_CALL_RIP,
            wrapper_rip=WRAPPER_RIP,
            caller_return_rip=CALLER_RETURN_RIP,
            caller_call_byte_digest=CALLER_DIGEST,
            live_object_policy=POLICY,
            ordered_startup_policy=STARTUP_POLICY,
        )


@pytest.mark.parametrize(
    "drift",
    (
        "early_constructor_main_return",
        "shadow_helper",
        "libc_frame",
        "zero_main_ssp",
        "uint64_overflow",
        "claimed_history",
    ),
)
def test_live_result_rejects_hostile_ordered_startup_drift(drift: str) -> None:
    result = _live_result()
    ordered = result["ordered_startup_evidence"]
    if drift == "early_constructor_main_return":
        ordered["main_entry"]["stack_return_rip"] = CALLER_RETURN_RIP
    elif drift == "shadow_helper":
        ordered["main_entry"]["shadow_helper_return_rip"] += 1
    elif drift == "libc_frame":
        ordered["main_entry"]["libc_rbp"] -= 8
    elif drift == "zero_main_ssp":
        ordered["startup_call"]["ssp_before"] = 24
        ordered["startup_call"]["ssp_after"] = 16
        ordered["main_entry"]["ssp"] = 0
    elif drift == "uint64_overflow":
        shift = 1 << 64
        for key in ("rsp_before", "rsp_after", "ssp_before", "ssp_after"):
            ordered["startup_call"][key] += shift
        for key in ("rsp", "ssp", "rbp", "libc_rbp"):
            ordered["main_entry"][key] += shift
    else:
        ordered["gap_free_history"] = True

    with pytest.raises(RuntimeError, match="ordered-startup"):
        PROBE._require_live_result(
            result,
            image_id=IMAGE,
            authority=AUTHORITY,
            docker_prefix=DOCKER_PREFIX,
            elf_sha256=APP_SHA,
            launcher_sha256=LAUNCHER_SHA,
            plan_sha256=PLAN_SHA,
            caller_call_rip=CALLER_CALL_RIP,
            wrapper_rip=WRAPPER_RIP,
            caller_return_rip=CALLER_RETURN_RIP,
            caller_call_byte_digest=CALLER_DIGEST,
            live_object_policy=POLICY,
            ordered_startup_policy=STARTUP_POLICY,
        )


@pytest.mark.parametrize(
    ("drift", "message"),
    (
        ("delta_bool", "credential boundary"),
        ("candidate_filter_float", "profiles"),
        ("candidate_cap_bool", "profiles"),
        ("candidate_uid_float", "profiles"),
        ("caller_tid_bool", "outer CALL transition"),
        ("caller_rsp_float", "outer CALL transition"),
        ("held_count_bool", "held_object_count"),
        ("map_count_float", "object_map_count"),
        ("writable_count_bool", "writable_object_fd_count"),
        ("bias_count_float", "load_bias_count"),
        ("seal_non_text", "object_seal_sha256"),
        ("verdict_clear_int", "exact safe clear"),
        ("cleanup_int", "cleanup"),
    ),
)
def test_live_result_rejects_type_confused_safe_evidence(
    drift: str,
    message: str,
) -> None:
    result = _live_result()
    if drift == "delta_bool":
        result["credential_evidence"]["seccomp_filter_delta"] = True
    elif drift == "candidate_filter_float":
        result["credential_evidence"]["candidate"]["seccomp_filters"] = 2.0
    elif drift == "candidate_cap_bool":
        result["credential_evidence"]["candidate"]["cap_effective"] = False
    elif drift == "candidate_uid_float":
        result["credential_evidence"]["candidate"]["uids"][0] = 65_534.0
    elif drift == "caller_tid_bool":
        result["outer_call_evidence"]["tid"] = True
    elif drift == "caller_rsp_float":
        result["outer_call_evidence"]["rsp_before"] = float(0x8010)
    elif drift == "held_count_bool":
        result["held_object_count"] = True
    elif drift == "map_count_float":
        result["object_map_count"] = 25.0
    elif drift == "writable_count_bool":
        result["writable_object_fd_count"] = False
    elif drift == "bias_count_float":
        result["load_bias_count"] = 5.0
    elif drift == "seal_non_text":
        result["object_seal_sha256"] = b"1" * 64
    elif drift == "verdict_clear_int":
        result["verdict"]["clear"] = 1
    else:
        result["cleanup_evidence"]["pidfd_kill_used"] = 1

    with pytest.raises(RuntimeError, match=message):
        PROBE._require_live_result(
            result,
            image_id=IMAGE,
            authority=AUTHORITY,
            docker_prefix=DOCKER_PREFIX,
            elf_sha256=APP_SHA,
            launcher_sha256=LAUNCHER_SHA,
            plan_sha256=PLAN_SHA,
            caller_call_rip=CALLER_CALL_RIP,
            wrapper_rip=WRAPPER_RIP,
            caller_return_rip=CALLER_RETURN_RIP,
            caller_call_byte_digest=CALLER_DIGEST,
            live_object_policy=POLICY,
            ordered_startup_policy=STARTUP_POLICY,
        )


def test_main_emits_one_non_authoritative_json_object_on_failure(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        PROBE,
        "run_probe",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("closed")),
    )

    assert PROBE.main([]) == 1
    captured = capsys.readouterr()
    assert captured.err == ""
    lines = captured.out.splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0]) == {
        "supported": False,
        "non_authoritative": True,
        "reason": "closed",
    }


def test_main_emits_confined_payload_as_exact_canonical_json(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    payload = {"z": [1, 2], "a": {"value": True}}
    monkeypatch.setattr(PROBE, "run_probe", lambda **_kwargs: payload)

    assert PROBE.main(["--profile", "confined-eager"]) == 0
    assert capsys.readouterr().out == json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def test_main_expands_g6i9c_selector_to_exact_live_prerequisites(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    observed: dict[str, Any] = {}

    def run_probe(**kwargs: Any) -> dict[str, Any]:
        observed.update(kwargs)
        return {"non_authoritative": True}

    monkeypatch.setattr(PROBE, "run_probe", run_probe)

    assert PROBE.main([
        "--ordinary-plt-reachability-capture",
        "--profile",
        "confined-eager",
        "--timeout",
        "900",
    ]) == 0
    assert json.loads(capsys.readouterr().out) == {"non_authoritative": True}
    for name in (
        "runtime_resolver_candidate_capture",
        "dynamic_plt_live_capture",
        "dynamic_plt_interposition_capture",
        "ordinary_plt_slot_protection_plan_capture",
        "ordinary_plt_slot_protection_live_capture",
        "ordinary_plt_reachability_capture",
    ):
        assert observed[name] is True


def test_main_compacts_requested_history_after_probe_validation(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    history = {"large": "history"}
    monkeypatch.setattr(
        PROBE,
        "run_probe",
        lambda **_kwargs: {
            "non_authoritative": True,
            "pre_root_history_capture": history,
        },
    )
    monkeypatch.setattr(
        PROBE,
        "compact_pre_root_history_capture",
        lambda value: {"compacted": value is history},
    )

    assert PROBE.main([
        "--pre-root-history-capture",
        "--compact-pre-root-history",
    ]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert "pre_root_history_capture" not in payload
    assert payload["pre_root_history_site_graph"] == {"compacted": True}


def test_main_rejects_compaction_without_history_before_running_probe(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        PROBE,
        "run_probe",
        lambda **_kwargs: pytest.fail("invalid compaction reached live probe"),
    )

    assert PROBE.main(["--compact-pre-root-history"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload == {
        "non_authoritative": True,
        "reason": (
            "--compact-pre-root-history requires --pre-root-history-capture"
        ),
        "supported": False,
    }


def test_audit_has_no_verifier_or_f6_telemetry_wiring() -> None:
    text = SCRIPT.read_text(encoding="utf-8")

    for forbidden in (
        "check_record(",
        "verification.engine",
        "_probe_many(",
        "telemetry[",
        "STRICT_C_TEST_EVOLUTION",
        "admission",
        "reward",
    ):
        assert forbidden not in text
    assert '"non_authoritative": True' in text


@pytest.mark.skipif(
    os.environ.get("STRICT_C_LIVE_DOCKER_TESTS") != "1",
    reason="explicit immutable-Docker Phase-1D5 integration check",
)
def test_live_immutable_docker_one_row_phase1d5() -> None:
    result = PROBE.run_probe(timeout=60.0)

    assert result["supported"] is True
    assert result["non_authoritative"] is True
    assert result["row_count"] == 1
    assert result["execution_lane"] == "immutable_container"
    assert result["container_image"].startswith("sha256:")
    assert result["compiler"].startswith("gcc 13.")
    assert result["compiler_target"] == "x86_64-linux-gnu"
    assert result["elf_type"] == "ET_EXEC"
    assert len(result["elf_sha256"]) == 64
    assert len(result["launcher_sha256"]) == 64
    assert len(result["manifest_sha256"]) == 64
    assert len(result["plan_sha256"]) == 64
    trace = result["trace"]
    assert result["schema"] == (
        "forward-edge-f6-phase1d5d2-candidate-graph-capability-v5d1"
    )
    assert trace["schema"] == (
        "forward-edge-held-trace-capability-phase1d5d2-v5d1"
    )
    assert trace["backend"] == (
        "linux-ptrace-held-phase1d5d2-candidate-graph-x86_64-v5d1"
    )
    assert trace["non_authoritative"] is True
    assert trace["supported"] is True
    assert trace["outer_call_count"] == 1
    assert trace["trusted_call_count"] == 1
    assert trace["call_count"] == 0
    assert trace["return_count"] == 1
    assert trace["step_count"] == 1
    assert trace["live_object_policy_sha256"] == POLICY.policy_sha256
    assert trace["ordered_startup_policy_sha256"] == (
        STARTUP_POLICY.policy_sha256
    )
    assert trace["ordered_startup_count"] == 1
    assert trace["main_entry_count"] == 1
    assert trace["decoder_policy_sha256"] == result["decoder_policy_sha256"]


    assert trace["decoder_map_sha256"] == result["decoder_map_sha256"]
    assert trace["candidate_graph_sha256"] == result["candidate_graph_sha256"]
    assert trace["candidate_manifest_sha256"] == result[
        "candidate_manifest_sha256"
    ]
    assert trace["candidate_manifest_sha256"] == result["manifest_sha256"]
    assert len(trace["decoder_root_object_seal_sha256"]) == 64
    assert len(trace["decoder_seal_sha256"]) == 64
    assert trace["decoder_span_count"] == 5
    assert trace["indirect_site_rule_count"] == 2
    assert trace["runtime_indirect_site_count"] == 2
    assert trace["held_fd_decoder_bound"] is True
    assert trace["observed_startup_site_targets_bound"] is True
    assert trace["candidate_graph_complete"] is True
    assert trace["candidate_indirect_targets_bound"] is True
    assert trace["complete_decoder_graph"] is False
    assert trace["decoder_seal_evidence"]["policy_sha256"] == (
        trace["decoder_policy_sha256"]
    )
    assert trace["object_closure_sha256"] == POLICY.expected_closure_sha256
    assert trace["kernel_policy_sha256"] == (
        POLICY.expected_kernel_policy_sha256
    )
    assert len(trace["object_seal_sha256"]) == 64
    assert trace["held_object_count"] == 5
    assert trace["object_map_count"] == 25
    assert trace["writable_object_fd_count"] == 0
    assert trace["load_bias_count"] == 5
    ordered = trace["ordered_startup_evidence"]
    assert ordered["non_authoritative"] is True
    assert ordered["gap_free_history"] is False
    assert ordered["startup_call"]["rip_before"] == (
        STARTUP_POLICY.root_call_rip
    )
    assert ordered["startup_call"]["root_block_sha256"] == (
        STARTUP_POLICY.root_block_sha256
    )
    assert ordered["main_entry"]["rip"] == STARTUP_POLICY.caller_rip
    assert trace["verdict"] == {
        "clear": True,
        "reason": "authenticated root RET",
        "calls": 0,
        "returns": 1,
        "steps": 1,
    }
    credentials = trace["credential_evidence"]
    supervisor_filters = credentials["supervisor"]["seccomp_filters"]
    expected_credentials = _credential_evidence(
        supervisor_filters=supervisor_filters,
        candidate_filters=supervisor_filters + 1,
    )
    assert credentials["supervisor"] == expected_credentials["supervisor"]
    assert credentials["candidate"] == expected_credentials["candidate"]
    assert credentials["uid_separated"] is True
    assert credentials["gid_separated"] is True
    assert credentials["seccomp_filter_delta"] == 1
    assert all(trace["cleanup_evidence"].values())


@pytest.mark.skipif(
    os.environ.get("STRICT_C_LIVE_DOCKER_TESTS") != "1",
    reason="explicit immutable-Docker ordinary-PLT protection check",
)
def test_live_ordinary_plt_slots_become_terminally_immutable() -> None:
    result = PROBE.run_probe(
        timeout=360.0,
        profile="confined-eager",
        runtime_resolver_candidate_capture=True,
        dynamic_plt_live_capture=True,
        dynamic_plt_interposition_capture=True,
        ordinary_plt_slot_protection_live_capture=True,
    )

    assert result["schema"] == (
        "forward-edge-f6-confined-eager-ordinary-plt-slot-immutability-v1"
    )
    assert result["supported"] is True
    assert result["ordinary_plt_protected_slot_count"] == 63
    assert result["ordinary_plt_protection_page_count"] == 2
    assert result["ordinary_plt_mprotect_call_count"] == 2
    assert result["ordinary_plt_live_page_protection_observed"] is True
    assert result["ordinary_plt_post_root_immutability_bound"] is True
    assert result["ordinary_plt_root_state_restored"] is True
    assert result["ordinary_plt_kill_all_filter_installed"] is True
    assert result["ordinary_plt_seccomp_filter_count_after"] == (
        result["ordinary_plt_seccomp_filter_count_before"] + 1
    )
    trace = result["trace"]
    assert trace["decoder_root_only_terminal"] is True
    assert trace["ordered_startup_count"] == 0
    assert trace["outer_call_count"] == 0
    assert trace["trusted_call_count"] == 0
    assert all(trace["cleanup_evidence"].values())


@pytest.mark.skipif(
    os.environ.get("STRICT_C_LIVE_DOCKER_TESTS") != "1",
    reason="explicit immutable-Docker confined calibration check",
)
def test_live_confined_pre_root_diagnostic_remains_unbound() -> None:
    result = PROBE.run_probe(
        timeout=60.0,
        profile="confined-eager",
        confined_pre_root_policy_calibration=True,
    )
    calibration = result["startup_syscall_calibration"]

    assert result["schema"] == (
        "forward-edge-f6-confined-eager-pre-root-policy-calibration-v1"
    )
    assert len(calibration["pre_root_normalized_rows"]) == 197
    assert calibration["pre_root_normalized_sequence_sha256"] == (
        PROBE.hashlib.sha256(
            PROBE.json.dumps(
                calibration["pre_root_normalized_rows"],
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
            ).encode("ascii")
        ).hexdigest()
    )
    assert result["calibration_only"] is True
    assert result["pre_root_syscall_policy_loaded_before_trace"] is False
    assert result["pre_root_syscall_policy_matches_observation"] is False
    assert result["trace"]["cleanup_evidence"] == {
        "container_removed": True,
        "pidfd_kill_used": True,
        "proc_absent": True,
        "tracee_reaped": True,
        "waitable_tracees_drained": True,
    }


@pytest.mark.skipif(
    os.environ.get("STRICT_C_LIVE_DOCKER_TESTS") != "1",
    reason="explicit immutable-Docker confined policy-match check",
)
def test_live_confined_pre_root_policy_matches_fresh_trace() -> None:
    result = PROBE.run_probe(
        timeout=60.0,
        profile="confined-eager",
        startup_syscall_calibration=True,
    )

    assert result["pre_root_syscall_policy_loaded_before_trace"] is True
    assert result["pre_root_syscall_policy_matches_observation"] is True
    assert result["pre_root_syscall_policy_sha256"] == (
        "bb6d4b189a7a4b52992644bd403f6a8cdd15a2bce7d08c4a5e816c2bc7e18afb"
    )
    assert len(result["pre_root_syscall_policy_match_sha256"]) == 64
    assert result["verifier_authority"] is False
    assert result["rollout_authority"] is False


@pytest.mark.skipif(
    os.environ.get("STRICT_C_LIVE_DOCKER_TESTS") != "1",
    reason="explicit immutable-Docker confined runtime relocation check",
)
def test_live_confined_runtime_relocation_matches_exact_pins() -> None:
    result = PROBE.run_probe(
        timeout=60.0,
        profile="confined-eager",
        runtime_relocation_capture=True,
    )

    assert result["schema"] == (
        "forward-edge-f6-confined-eager-runtime-relocations-v1"
    )
    assert result["runtime_relocation_count"] == 1_389
    assert result["reserved_pltgot_word_count"] == 12
    assert result["runtime_control_target_count"] == 191
    assert result["runtime_zero_control_value_count"] == 2
    assert result["runtime_relocation_read_call_count"] == 378
    assert result["runtime_relocation_observed_byte_count"] == 22_416
    assert result["runtime_control_target_policy_sha256"] == (
        PROBE._EXPECTED_CONFINED_RUNTIME_CONTROL_TARGET_POLICY_SHA256
    )
    assert result["runtime_reserved_pltgot_policy_sha256"] == (
        PROBE._EXPECTED_CONFINED_RUNTIME_RESERVED_PLTGOT_POLICY_SHA256
    )
    assert result["trace"]["cleanup_evidence"] == {
        "container_removed": True,
        "pidfd_kill_used": True,
        "proc_absent": True,
        "tracee_reaped": True,
        "waitable_tracees_drained": True,
    }
    assert result["complete_decoder_graph"] is False
    assert result["gap_free_history"] is False
    assert result["confinement_complete"] is False
    assert result["verifier_authority"] is False
    assert result["rollout_authority"] is False


@pytest.mark.skipif(
    os.environ.get("STRICT_C_LIVE_DOCKER_TESTS") != "1",
    reason="explicit immutable-Docker G6H resolver-candidate check",
)
def test_live_confined_runtime_resolver_candidates_match_exact_pin() -> None:
    result = PROBE.run_probe(
        timeout=180.0,
        profile="confined-eager",
        runtime_resolver_candidate_capture=True,
    )

    assert re.fullmatch(
        r"[0-9a-f]{64}",
        result["runtime_resolver_candidate_inventory_sha256"],
    )
    assert result["runtime_resolver_disposition_count"] == 73
    assert result["runtime_resolver_candidate_count"] == 71
    assert result["runtime_resolver_ifunc_candidate_count"] == 5
    assert result["runtime_resolver_irelative_candidate_count"] == 66
    assert result["runtime_resolver_zero_count"] == 2
    assert re.fullmatch(
        r"[0-9a-f]{64}", result["ordinary_plt_slot_census_sha256"]
    )
    assert result["ordinary_plt_source_candidate_count"] == (
        PROBE._EXPECTED_ORDINARY_PLT_SOURCE_CANDIDATE_COUNT
    )
    assert result["ordinary_plt_read_only_matching_slot_count"] == (
        PROBE._EXPECTED_ORDINARY_PLT_READ_ONLY_MATCHING_SLOT_COUNT
    )
    assert result["ordinary_plt_writable_slot_count"] == (
        PROBE._EXPECTED_ORDINARY_PLT_WRITABLE_SLOT_COUNT
    )
    assert result["ordinary_plt_runtime_target_mismatch_count"] == (
        PROBE._EXPECTED_ORDINARY_PLT_RUNTIME_TARGET_MISMATCH_COUNT
    )
    assert re.fullmatch(
        r"[0-9a-f]{64}", result["dynamic_plt_slot_plan_inventory_sha256"]
    )
    assert result["dynamic_plt_matching_writable_plan_count"] == (
        PROBE._EXPECTED_ORDINARY_PLT_WRITABLE_SLOT_COUNT
    )
    assert result["dynamic_plt_causality_blocked_count"] == (
        PROBE._EXPECTED_ORDINARY_PLT_RUNTIME_TARGET_MISMATCH_COUNT
    )
    assert result["dynamic_plt_read_only_snapshot_count"] == (
        PROBE._EXPECTED_ORDINARY_PLT_READ_ONLY_MATCHING_SLOT_COUNT
    )
    assert result["dynamic_plt_runtime_revalidation_observed"] is False
    assert result["dynamic_plt_runtime_history_bound"] is False
    assert result["dynamic_plt_single_task_topology_bound"] is False
    assert result["resolver_causality_bound"] is False
    assert result["slot_immutability_bound"] is False
    assert result["trace"]["schema"] == (
        "forward-edge-held-trace-capability-phase1d5d8i4d1g6h-v5d1"
    )
    assert result["trace"]["cleanup_evidence"] == {
        "container_removed": True,
        "pidfd_kill_used": True,
        "proc_absent": True,
        "tracee_reaped": True,
        "waitable_tracees_drained": True,
    }
    assert result["complete_decoder_graph"] is False
    assert result["confinement_complete"] is False
    assert result["verifier_authority"] is False
    assert result["rollout_authority"] is False


@pytest.mark.skipif(
    os.environ.get("STRICT_C_LIVE_DOCKER_TESTS") != "1",
    reason="explicit immutable-Docker G6I3 dynamic PLT live check",
)
def test_live_dynamic_plt_root_excursions_bind_all_matching_jumps() -> None:
    result = PROBE.run_probe(
        timeout=240.0,
        profile="confined-eager",
        runtime_resolver_candidate_capture=True,
        dynamic_plt_live_capture=True,
    )

    assert result["schema"] == (
        "forward-edge-f6-confined-eager-dynamic-plt-live-v1"
    )
    assert result["dynamic_plt_live_transition_count"] == 56
    assert result["dynamic_plt_runtime_revalidation_observed"] is True
    assert result["dynamic_plt_single_task_topology_bound"] is True
    assert result["dynamic_plt_live_parent_transport_bound"] is True
    assert result["dynamic_plt_diagnostic_root_excursion"] is True
    assert result["dynamic_plt_natural_execution_history_bound"] is False
    assert result["dynamic_plt_runtime_history_bound"] is False
    assert result["dynamic_plt_causality_blocked_count"] == 7
    assert result["resolver_causality_bound"] is False
    assert result["confinement_complete"] is False
    assert result["verifier_authority"] is False
    assert result["rollout_authority"] is False
    assert result["trace"]["schema"] == (
        "forward-edge-held-trace-capability-phase1d5d8i4d1g6i3-v5d9a"
    )


def test_dynamic_plt_live_capture_requires_resolver_inventory() -> None:
    with pytest.raises(
        ValueError, match="requires resolver candidate capture"
    ):
        PROBE.run_probe(dynamic_plt_live_capture=True)


def test_live_protection_reserves_more_terminal_time_than_root_excursions() -> None:
    assert PROBE._DYNAMIC_PLT_LIVE_TIMEOUT_SECONDS == 180.0
    assert PROBE._ORDINARY_PLT_PROTECTION_LIVE_TIMEOUT_SECONDS == 300.0


def test_dynamic_plt_interposition_requires_live_capture() -> None:
    with pytest.raises(ValueError, match="requires dynamic PLT live"):
        PROBE.run_probe(dynamic_plt_interposition_capture=True)


def test_ordinary_plt_protection_plan_requires_interposition() -> None:
    with pytest.raises(ValueError, match="requires interposition"):
        PROBE.run_probe(ordinary_plt_slot_protection_plan_capture=True)


def test_ordinary_plt_rule_binding_requires_live_protection() -> None:
    with pytest.raises(ValueError, match="requires live protection capture"):
        PROBE.run_probe(
            ordinary_plt_rule_binding_consumer=lambda _binding: None,
        )


def test_runtime_resolver_consumer_requires_live_protection() -> None:
    with pytest.raises(ValueError, match="requires live protection capture"):
        PROBE.run_probe(
            runtime_resolver_candidate_consumer=lambda _inventory: None,
        )


def test_ordinary_plt_reachability_requires_live_protection() -> None:
    with pytest.raises(ValueError, match="requires live protection capture"):
        PROBE.run_probe(ordinary_plt_reachability_capture=True)


def test_missing_operand_consumer_requires_g6i9c_reachability() -> None:
    with pytest.raises(ValueError, match="requires G6I9C reachability"):
        PROBE.run_probe(
            missing_operand_census_consumer=lambda _census: None,
        )


def test_resolver_rule_reachability_requires_causality_and_g6i9c() -> None:
    with pytest.raises(
        ValueError,
        match="requires causality tracing and G6I9C",
    ):
        PROBE.run_probe(resolver_rule_reachability_capture=True)


def test_nonzero_terminal_capture_requires_resolver_causality() -> None:
    with pytest.raises(
        ValueError,
        match="requires resolver causality",
    ):
        PROBE.run_probe(nonzero_addend_terminal_monitor_capture=True)


def test_nonzero_terminal_consumer_requires_capture() -> None:
    with pytest.raises(ValueError, match="requires terminal capture"):
        PROBE.run_probe(
            nonzero_addend_terminal_consumer=lambda *_evidence: None,
        )


def test_glob_dat_terminal_capture_requires_isolated_resolver_causality() -> None:
    with pytest.raises(
        ValueError,
        match="requires isolated resolver causality",
    ):
        PROBE.run_probe(glob_dat_terminal_monitor_capture=True)
    with pytest.raises(ValueError, match="requires terminal capture"):
        PROBE.run_probe(
            glob_dat_terminal_consumer=lambda *_evidence: None,
        )


def test_startup_singleton_capture_requires_isolated_resolver_causality() -> None:
    with pytest.raises(
        ValueError,
        match="requires isolated resolver causality",
    ):
        PROBE.run_probe(startup_singleton_monitor_capture=True)
    with pytest.raises(ValueError, match="requires terminal capture"):
        PROBE.run_probe(
            startup_singleton_consumer=lambda *_evidence: None,
        )


def test_lazy_jump_slot_capture_requires_startup_singleton() -> None:
    with pytest.raises(
        ValueError,
        match="requires startup singleton",
    ):
        PROBE.run_probe(lazy_jump_slot_monitor_capture=True)
    with pytest.raises(ValueError, match="requires terminal capture"):
        PROBE.run_probe(
            lazy_jump_slot_consumer=lambda *_evidence: None,
        )


def test_resolver_frontier_census_requires_rule_reachability() -> None:
    with pytest.raises(
        ValueError,
        match="requires resolver rule reachability",
    ):
        PROBE.run_probe(resolver_frontier_census_capture=True)


def test_resolver_frontier_consumer_requires_capture_and_callable() -> None:
    with pytest.raises(ValueError, match="must be callable"):
        PROBE.run_probe(resolver_frontier_census_consumer=object())
    with pytest.raises(ValueError, match="requires frontier capture"):
        PROBE.run_probe(
            resolver_frontier_census_consumer=lambda _census: None,
        )


def test_held_adapter_forwards_exact_rule_binding_consumer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    consumer = lambda _binding: None
    resolver_rule_consumer = lambda _binding: None
    resolver_consumer = lambda _inventory: None
    nonzero_consumer = lambda *_evidence: None
    glob_dat_consumer = lambda *_evidence: None
    lazy_consumer = lambda *_evidence: None
    object_bytes_consumer = lambda *_evidence: None
    transcript_consumer = lambda _evidence: None
    sentinel = {"supported": True}
    observed: dict[str, Any] = {}

    def run_trace(_plan: object, **kwargs: Any) -> dict[str, Any]:
        observed.update(kwargs)
        return sentinel

    monkeypatch.setattr(PROBE.duplex_probe, "run_held_trace", run_trace)
    result = PROBE._run_held_trace(
        object(),
        container_image=IMAGE,
        cc="gcc",
        timeout=10.0,
        docker_prefix=DOCKER_PREFIX,
        decoder_policy=object(),  # type: ignore[arg-type]
        decoder=object(),
        ordinary_plt_slot_protection_plan=True,
        ordinary_plt_slot_protection_live=True,
        runtime_resolver_candidate_consumer=resolver_consumer,
        ordinary_plt_rule_binding_consumer=consumer,
        resolver_rule_binding_consumer=resolver_rule_consumer,
        resolver_causality_trace=True,
        nonzero_addend_terminal_selector=object(),
        nonzero_addend_terminal_consumer=nonzero_consumer,
        glob_dat_terminal_selector=object(),
        glob_dat_terminal_consumer=glob_dat_consumer,
        lazy_jump_slot_selector=object(),
        lazy_jump_slot_consumer=lazy_consumer,
        decoder_object_bytes_consumer=object_bytes_consumer,
        asan_write_transcript_consumer=transcript_consumer,
        pre_relocation_boundary_plan=object(),
        confinement_application_plan=object(),
    )

    assert result is sentinel
    assert observed["ordinary_plt_rule_binding_consumer"] is consumer
    assert observed["resolver_rule_binding_consumer"] is resolver_rule_consumer
    assert (
        observed["runtime_resolver_candidate_consumer"]
        is resolver_consumer
    )
    assert observed["nonzero_addend_terminal_selector"] is not None
    assert observed["nonzero_addend_terminal_consumer"] is nonzero_consumer
    assert observed["glob_dat_terminal_selector"] is not None
    assert observed["glob_dat_terminal_consumer"] is glob_dat_consumer
    assert observed["lazy_jump_slot_selector"] is not None
    assert observed["lazy_jump_slot_consumer"] is lazy_consumer
    assert (
        observed["decoder_object_bytes_consumer"]
        is object_bytes_consumer
    )
    assert observed["asan_write_transcript_consumer"] is transcript_consumer


def test_g6i9c_adapter_reuses_retained_g6f_index_and_keeps_authority_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = object.__new__(PROBE.EagerPltCandidateInventory)
    binding = object.__new__(PROBE.OrdinaryPltIndependentRuleBinding)
    startup = object()
    index = SimpleNamespace(_startup=startup)
    object.__setattr__(source, "_source", SimpleNamespace(_index=index))
    source_canonical_calls = 0

    def source_canonical(self: object, _deadline: float | None = None) -> bytes:
        nonlocal source_canonical_calls
        assert self is source
        source_canonical_calls += 1
        return b'{"source":1}'

    monkeypatch.setattr(
        PROBE.EagerPltCandidateInventory,
        "canonical_bytes",
        source_canonical,
    )
    monkeypatch.setattr(
        PROBE.OrdinaryPltIndependentRuleBinding,
        "canonical_bytes",
        lambda self: b'{"binding":1}'
        if self is binding
        else pytest.fail("wrong terminal binding"),
    )
    historical = SimpleNamespace(inventory_sha256="a" * 64)
    reachability = SimpleNamespace(
        _binding_bytes=b'{"binding":1}',
        post_root_slot_immutability_bound=True,
        independent_indirect_rules_complete=False,
        complete_decoder_graph=False,
        verifier_authority=False,
        reachable_row_count=12,
        bound_indirect_site_count=4,
        missing_independent_rule_count=8,
    )
    partition = SimpleNamespace(
        _inventory_bytes=b'{"reachability":1}',
        post_root_slot_immutability_bound=True,
        independent_indirect_rules_complete=False,
        complete_decoder_graph=False,
        verifier_authority=False,
    )
    census = SimpleNamespace(
        canonical_bytes=lambda _deadline=None: b'{"census":1}',
        _source_bytes=b'{"partition":1}',
        post_root_slot_immutability_bound=True,
        independent_indirect_rules_complete=False,
        complete_decoder_graph=False,
        verifier_authority=False,
        register_operand_count=5,
        base_index_memory_operand_count=2,
        rip_relative_memory_operand_count=1,
    )
    object.__setattr__(binding, "rule_count", 63)
    monkeypatch.setattr(PROBE, "load_phase1d5_confined_eager_libgcc_jump_table_policy", lambda: object())
    monkeypatch.setattr(PROBE, "bind_phase1d5_libgcc_jump_tables", lambda observed, _policy: "libgcc" if observed is startup else pytest.fail("rebuilt startup"))
    monkeypatch.setattr(PROBE, "load_phase1d5_confined_root_authority", lambda: "roots")
    monkeypatch.setattr(PROBE, "inventory_independent_rule_reachability", lambda *args, **_kwargs: "independent" if args[0] is index else pytest.fail("rebuilt index"))
    monkeypatch.setattr(PROBE, "bind_guarded_jump_tables", lambda *_args, **_kwargs: "guarded")
    monkeypatch.setattr(PROBE, "extend_guarded_rule_reachability", lambda *_args, **_kwargs: "guarded-reachability")
    monkeypatch.setattr(PROBE, "bind_local_guarded_jump_tables", lambda *_args, **_kwargs: "local")
    monkeypatch.setattr(PROBE, "audit_local_guarded_reachability", lambda *_args, **_kwargs: historical)
    monkeypatch.setattr(PROBE, "extend_ordinary_plt_rule_reachability", lambda previous, observed, **_kwargs: reachability if previous is historical and observed is binding else pytest.fail("cross-spliced G6I9C"))
    monkeypatch.setattr(PROBE, "bind_partitioned_reachability", lambda observed, **_kwargs: partition if observed is reachability else pytest.fail("wrong partition source"))
    monkeypatch.setattr(PROBE, "bind_missing_operand_census", lambda observed, **_kwargs: census if observed is partition else pytest.fail("wrong census source"))

    observed_censuses: list[object] = []
    result = PROBE._build_ordinary_plt_g6i9c_evidence(
        source=source,
        binding=binding,
        work_deadline=PROBE.time.monotonic() + 5,
        missing_operand_census_consumer=observed_censuses.append,
    )

    assert result["ordinary_plt_rule_count"] == 63
    assert result["reachable_row_count"] == 12
    assert result["missing_independent_rule_count"] == 8
    assert result["post_root_slot_immutability_bound"] is True
    assert result["independent_indirect_rules_complete"] is False
    assert result["verifier_authority"] is False
    assert source_canonical_calls == 1
    assert observed_censuses == [census]


def _protection_payload_fixture() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    site = [0, 0x1000]
    slot = 0x102000
    value = 0x203000
    value_sha256 = hashlib.sha256(value.to_bytes(8, "little")).hexdigest()
    relocation_sha256 = "a" * 64
    dynamic = {"plans": [[
        site,
        "jump_indirect",
        0x101000,
        6,
        "b" * 64,
        slot,
        [1, 0x3000],
        value,
        value_sha256,
        relocation_sha256,
        "writable_slot",
    ]]}
    ordinary = {"evidence": [[
        site,
        "jump_indirect",
        0x2000,
        relocation_sha256,
        [],
        [1, 0x3000],
        [1, 0x3000],
        slot,
        value,
        value_sha256,
        "c" * 64,
        0x102000,
        0x103000,
        "rw-p",
        "writable_slot",
    ]]}
    protection: dict[str, Any] = {
        "backend": "ordinary-plt-post-root-page-protection-plan-x86_64-v1",
        "flags": {},
        "mprotect_call_count": 1,
        "page_count": 1,
        "page_size": 4096,
        "pages": [[
            0x102000,
            0x103000,
            0x102000,
            0x103000,
            "rw-p",
            [[slot, value, value_sha256, site, relocation_sha256]],
        ]],
        "schema_version": 1,
        "slot_count": 1,
        "source_inventory_sha256": "d" * 64,
        "spans": [[
            0x102000,
            0x103000,
            0x102000,
            0x103000,
            1,
            "r--p",
        ]],
    }
    protection["plan_sha256"] = hashlib.sha256(
        b"c-models-ordinary-plt-slot-protection-plan-v1\0"
        + json.dumps(
            protection,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")
    ).hexdigest()
    return protection, dynamic, ordinary


def test_protection_row_validator_cross_binds_geometry_and_sources() -> None:
    protection, dynamic, ordinary = _protection_payload_fixture()

    assert PROBE._valid_ordinary_plt_protection_rows(
        protection, dynamic, ordinary
    ) is True


def test_protection_row_validator_rejects_coherently_rehashed_span_drift() -> None:
    protection, dynamic, ordinary = _protection_payload_fixture()
    protection["spans"][0][1] = 0x104000
    unsigned = dict(protection)
    unsigned.pop("plan_sha256")
    protection["plan_sha256"] = hashlib.sha256(
        b"c-models-ordinary-plt-slot-protection-plan-v1\0"
        + json.dumps(
            unsigned,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")
    ).hexdigest()

    assert PROBE._valid_ordinary_plt_protection_rows(
        protection, dynamic, ordinary
    ) is False


def test_protection_row_validator_rejects_dynamic_source_cross_splice() -> None:
    protection, dynamic, ordinary = _protection_payload_fixture()
    dynamic["plans"][0][5] += 8

    assert PROBE._valid_ordinary_plt_protection_rows(
        protection, dynamic, ordinary
    ) is False


@pytest.mark.skipif(
    os.environ.get("STRICT_C_LIVE_DOCKER_TESTS") != "1",
    reason="explicit immutable-Docker G6I4 interposition check",
)
def test_live_interposed_dynamic_plt_binds_all_sixty_three_jumps() -> None:
    result = PROBE.run_probe(
        timeout=240.0,
        profile="confined-eager",
        runtime_resolver_candidate_capture=True,
        dynamic_plt_live_capture=True,
        dynamic_plt_interposition_capture=True,
    )

    assert result["schema"] == (
        "forward-edge-f6-confined-eager-interposed-dynamic-plt-live-v1"
    )
    assert result["dynamic_plt_live_transition_count"] == 63
    assert result["dynamic_plt_matching_writable_plan_count"] == 63
    assert result["dynamic_plt_causality_blocked_count"] == 0
    assert result["pre_root_interposition_count"] == 7
    assert result["dynamic_plt_interposition_causality_bound"] is True
    assert result["dynamic_plt_runtime_history_bound"] is False
    assert result["dynamic_plt_natural_execution_history_bound"] is False
    assert result["confinement_complete"] is False
    assert result["verifier_authority"] is False
    assert result["rollout_authority"] is False
    assert result["trace"]["schema"] == (
        "forward-edge-held-trace-capability-phase1d5d8i4d1g6i4-v5d9b"
    )


@pytest.mark.skipif(
    os.environ.get("STRICT_C_LIVE_DOCKER_TESTS") != "1",
    reason="explicit immutable-Docker G6I9A protection-plan check",
)
def test_live_ordinary_plt_protection_plan_covers_two_pages() -> None:
    result = PROBE.run_probe(
        timeout=240.0,
        profile="confined-eager",
        runtime_resolver_candidate_capture=True,
        dynamic_plt_live_capture=True,
        dynamic_plt_interposition_capture=True,
        ordinary_plt_slot_protection_plan_capture=True,
    )

    assert result["schema"] == (
        "forward-edge-f6-confined-eager-ordinary-plt-slot-protection-plan-v1"
    )
    assert result["ordinary_plt_protected_slot_count"] == 63
    assert result["ordinary_plt_protection_page_count"] == 2
    assert result["ordinary_plt_mprotect_call_count"] == 2
    assert result["ordinary_plt_live_page_protection_observed"] is False
    assert result["ordinary_plt_post_root_immutability_bound"] is False
    assert result["slot_immutability_bound"] is False
    assert result["trace"]["schema"] == (
        "forward-edge-held-trace-capability-phase1d5d8i4d1g6i9a-v5d9b"
    )
