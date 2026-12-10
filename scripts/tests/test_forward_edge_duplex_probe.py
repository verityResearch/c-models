"""Contract tests for the non-authoritative forward-edge duplex probe."""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any, NamedTuple

import pytest

from strict_c_pipeline.src.verification import (
    forward_edge_asan_interceptor_writer_plan as asan_writer_plan,
)
from strict_c_pipeline.src.verification import (
    forward_edge_collector_session as collector_session,
)
from strict_c_pipeline.src.verification import (
    forward_edge_collector_trace as collector_trace,
)
from strict_c_pipeline.src.verification import (
    forward_edge_missing_rip_pre_relocation_boundary as pre_relocation,
)
from strict_c_pipeline.src.verification.forward_edge_live_transport import (
    CollectorStepReplayEvidence,
)


SCRIPT = Path(__file__).parents[1] / "audits" / "forward_edge_duplex_probe.py"
SPEC = importlib.util.spec_from_file_location("forward_edge_duplex_probe", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
PROBE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PROBE)

NONCE = "0123456789abcdef0123456789abcdef"
DIGEST = "a" * 64
DOCKER_PREFIX = ["docker", "--host", "unix:///test/docker.sock"]
OWNER_TOKEN = "b" * 32
CONTAINER_ID = "c" * 64


def ready_line(
        *, nonce: str = NONCE, digest: str = DIGEST,
        pid: int = 41, pidfd: int = 7,
) -> bytes:
    return (
        f"READY\tv1\t{nonce}\t0\t{digest}\t6.17.0-test\tx86_64"
        f"\t{pid}\t{pidfd}"
        "\t23\t99\t23\t99\t12\t4\t0\t1\t3"
        "\t1\t1\t1\t1\t1\t1\t1"
    ).encode("ascii")


class FakeTransport:
    def __init__(self, lines: list[bytes]) -> None:
        self.lines = list(lines)
        self.writes: list[bytes] = []
        self.deadlines: list[float] = []
        self.eof_checked = False

    def read_line(self, deadline: float) -> bytes:
        self.deadlines.append(deadline)
        if not self.lines:
            raise AssertionError("unexpected protocol read")
        return self.lines.pop(0)

    def write(self, payload: bytes, deadline: float) -> None:
        self.deadlines.append(deadline)
        self.writes.append(payload)

    def expect_eof(self, deadline: float) -> None:
        self.deadlines.append(deadline)
        self.eof_checked = True
        if self.lines:
            raise RuntimeError("trailing bytes after DONE")


def test_parser_accepts_complete_ready_and_rejects_aliases() -> None:
    frame = PROBE._parse_frame(ready_line())

    assert frame == {
        "kind": "READY",
        "nonce": NONCE,
        "seq": 0,
        "sha256": DIGEST,
        "kernel": "6.17.0-test",
        "machine": "x86_64",
        "pid": 41,
        "pidfd": 7,
        "mount_dev": 23,
        "mount_ino": 99,
        "exe_dev": 23,
        "exe_ino": 99,
        "map_rows": 12,
        "executable_map_rows": 4,
        "writable_executable_map_rows": 0,
        "task_count": 1,
        "fd_count": 3,
        "protocol_fds_isolated": 1,
        "exe_path_exact": 1,
        "map_identity_exact": 1,
        "ptrace_exec_stop": 1,
        "exitkill_armed": 1,
        "traceexec_armed": 1,
        "parent_pid1": 1,
    }
    for malformed in (
        ready_line().replace(b"\t41\t", b"\t041\t", 1),
        ready_line(digest="A" * 64),
        ready_line(nonce="g" * 32),
        ready_line().replace(b"\tx86_64\t", b"\taarch64\t", 1),
        ready_line().replace(b"\t6.17.0-test\t", b"\tbad/kernel\t", 1),
        ready_line() + b"\textra",
        ready_line().replace(b"\tv1\t", b"\tv2\t", 1),
        ready_line() + b"\n",
    ):
        with pytest.raises(RuntimeError):
            PROBE._parse_frame(malformed)


def test_parser_and_ack_enforce_payload_and_frame_caps() -> None:
    payload = "ab" * PROBE._MAX_PAYLOAD_BYTES
    ping = PROBE._parse_frame(f"PING\tv1\t{NONCE}\t1\t{payload}")

    assert PROBE._build_ack(ping) == (
        f"ACK\tv1\t{NONCE}\t1\t{payload}\n"
    ).encode("ascii")
    for malformed in (
        f"PING\tv1\t{NONCE}\t0\taa",
        f"PING\tv1\t{NONCE}\t01\taa",
        f"PING\tv1\t{NONCE}\t1\ta",
        f"PING\tv1\t{NONCE}\t1\tGG",
        f"PING\tv1\t{NONCE}\t1\t{'aa' * (PROBE._MAX_PAYLOAD_BYTES + 1)}",
    ):
        with pytest.raises(RuntimeError):
            PROBE._parse_frame(malformed)
    with pytest.raises(RuntimeError, match="framing cap"):
        PROBE._parse_frame(b"X" * (PROBE._MAX_FRAME_BYTES + 1))
    with pytest.raises(RuntimeError, match="requires PING"):
        PROBE._build_ack({"kind": "ROUND"})


def test_exchange_binds_nonce_sequence_payload_and_cleanup() -> None:
    payloads = ("aa", "bb", "cc")
    rtts = (30, 10, 20)
    lines = [ready_line()]
    for sequence, (payload, rtt) in enumerate(zip(payloads, rtts), 1):
        lines.extend((
            f"PING\tv1\t{NONCE}\t{sequence}\t{payload}".encode("ascii"),
            f"ROUND\tv1\t{NONCE}\t{sequence}\t{rtt}".encode("ascii"),
        ))
    lines.append(f"DONE\tv1\t{NONCE}\t3\t1\t1\t1".encode("ascii"))
    transport = FakeTransport(lines)

    result = PROBE._exchange_protocol(
        transport,
        nonce=NONCE,
        rounds=3,
        payload_bytes=1,
        expected_sha256=DIGEST,
        deadline=PROBE.time.monotonic() + 5.0,
    )

    assert result["runtime_evidence"]["sha256"] == DIGEST
    assert result["rtt_samples_ns"] == [30, 10, 20]
    assert result["rtt_p50_ns"] == 20
    assert result["rtt_p95_ns"] == 30
    assert result["cleanup_evidence"]["pidfd_kill_used"] == 1
    assert transport.writes == [
        f"ACK\tv1\t{NONCE}\t{sequence}\t{payload}\n".encode("ascii")
        for sequence, payload in enumerate(payloads, 1)
    ]
    assert transport.lines == []
    assert transport.eof_checked is True


def test_exchange_rejects_valid_transcript_with_trailing_frame() -> None:
    transport = FakeTransport([
        ready_line(),
        f"PING\tv1\t{NONCE}\t1\taa".encode("ascii"),
        f"ROUND\tv1\t{NONCE}\t1\t10".encode("ascii"),
        f"DONE\tv1\t{NONCE}\t1\t1\t1\t1".encode("ascii"),
        b"TRAILING",
    ])

    with pytest.raises(RuntimeError, match="trailing bytes"):
        PROBE._exchange_protocol(
            transport,
            nonce=NONCE,
            rounds=1,
            payload_bytes=1,
            expected_sha256=DIGEST,
            deadline=PROBE.time.monotonic() + 5.0,
        )
    assert transport.eof_checked is True


@pytest.mark.parametrize(
    "bad_line, message",
    (
        (f"PING\tv1\t{NONCE}\t2\taa", "sequence"),
        (f"PING\tv1\t{'1' * 32}\t1\taa", "nonce"),
        (f"ROUND\tv1\t{NONCE}\t1\t9", "order"),
    ),
)
def test_state_rejects_replay_reorder_and_wrong_nonce(
        bad_line: str, message: str,
) -> None:
    state = PROBE._ProtocolState(
        nonce=NONCE,
        rounds=1,
        payload_bytes=1,
        expected_sha256=DIGEST,
    )
    state.consume(PROBE._parse_frame(ready_line()))

    with pytest.raises(RuntimeError, match=message):
        state.consume(PROBE._parse_frame(bad_line))


def test_ready_state_rejects_runtime_identity_or_isolation_gaps() -> None:
    good = PROBE._parse_frame(ready_line())
    mutations = (
        {"sha256": "b" * 64},
        {"mount_dev": 0, "exe_dev": 0},
        {"mount_ino": 0, "exe_ino": 0},
        {"exe_ino": 100},
        {"map_rows": 4097},
        {"executable_map_rows": 0},
        {"map_rows": 1, "executable_map_rows": 2},
        {"writable_executable_map_rows": 1},
        {"task_count": 2},
        {"fd_count": 4},
        {"protocol_fds_isolated": 0},
        {"ptrace_exec_stop": 0},
        {"exitkill_armed": 0},
        {"traceexec_armed": 0},
        {"parent_pid1": 0},
    )
    for mutation in mutations:
        state = PROBE._ProtocolState(
            nonce=NONCE,
            rounds=1,
            payload_bytes=1,
            expected_sha256=DIGEST,
        )
        frame = {**good, **mutation}
        with pytest.raises(RuntimeError, match="runtime evidence"):
            state.consume(frame)


@pytest.mark.parametrize(
    "rounds, payload_bytes, timeout",
    (
        (0, 1, 1.0),
        (PROBE._MAX_ROUNDS + 1, 1, 1.0),
        (True, 1, 1.0),
        (1, 0, 1.0),
        (1, PROBE._MAX_PAYLOAD_BYTES + 1, 1.0),
        (1, True, 1.0),
        (1, 1, 0.99),
        (1, 1, PROBE._MAX_TIMEOUT_SECONDS + 0.1),
        (1, 1, float("nan")),
        (1, 1, True),
    ),
)
def test_configuration_caps_fail_before_docker(
        rounds: Any, payload_bytes: Any, timeout: Any,
) -> None:
    with pytest.raises(ValueError):
        PROBE._validate_config(rounds, payload_bytes, timeout)


def test_post_resolution_commands_pin_endpoint_despite_context_drift(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    prefix = ["docker", "--host", "unix:///bound/docker.sock"]
    calls: list[list[str]] = []
    monkeypatch.setenv("DOCKER_CONTEXT", "attacker-remote")
    monkeypatch.setenv("DOCKER_HOST", "tcp://attacker.invalid:2376")

    def fake_run(
            command: list[str], *, timeout: float, output_cap: int = 65536,
    ) -> subprocess.CompletedProcess[str]:
        assert timeout > 0
        assert output_cap > 0
        calls.append(command)
        if "image" in command:
            return subprocess.CompletedProcess(
                command, 0, "sha256:" + "a" * 64 + "\n", ""
            )
        if "inspect" in command:
            return subprocess.CompletedProcess(command, 1, "", "not found")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(PROBE, "_run_process_capped", fake_run)
    assert PROBE._resolve_container_image(
        "mutable-tag", 1.0, docker_prefix=prefix
    ) == "sha256:" + "a" * 64
    PROBE._run_docker(
        ["immutable-image", "/bin/true"],
        name="pinned-test",
        timeout=1.0,
        cleanup_deadline=PROBE.time.monotonic() + 5.0,
        docker_prefix=prefix,
        owner_token=OWNER_TOKEN,
    )

    assert len(calls) == 5
    assert all(command[:3] == prefix for command in calls)
    assert [command[3] for command in calls] == [
        "image", "run", "inspect", "ps", "ps",
    ]
    assert (
        f"{PROBE._OWNERSHIP_LABEL}={OWNER_TOKEN}" in calls[1]
    )


def test_docker_endpoint_symlink_is_canonicalized_before_binding(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_path = tmp_path / "original.sock"
    replacement_path = tmp_path / "replacement.sock"
    configured_path = tmp_path / "docker.sock"
    daemon_id = "00000000-b077-42a3-8aa4-780f7319965c"
    calls: list[list[str]] = []
    monkeypatch.delenv("DOCKER_CONTEXT", raising=False)
    monkeypatch.delenv("DOCKER_TLS_VERIFY", raising=False)
    monkeypatch.delenv("DOCKER_CERT_PATH", raising=False)
    monkeypatch.setenv("DOCKER_HOST", f"unix://{configured_path}")

    with socket.socket(socket.AF_UNIX) as original_socket, socket.socket(
        socket.AF_UNIX
    ) as replacement_socket:
        original_socket.bind(str(original_path))
        replacement_socket.bind(str(replacement_path))
        configured_path.symlink_to(original_path)

        def fake_run(
                command: list[str], *, timeout: float, output_cap: int = 65536,
        ) -> subprocess.CompletedProcess[str]:
            assert timeout > 0
            assert output_cap > 0
            calls.append(command)
            if command == ["docker", "context", "show"]:
                return subprocess.CompletedProcess(command, 0, "default\n", "")
            return subprocess.CompletedProcess(command, 0, daemon_id + "\n", "")

        monkeypatch.setattr(PROBE, "_run_process_capped", fake_run)
        authority = PROBE._resolve_local_docker_authority(
            PROBE.time.monotonic() + 2.0
        )
        configured_path.unlink()
        configured_path.symlink_to(replacement_path)
        PROBE._assert_local_docker_authority_current(
            authority, deadline=PROBE.time.monotonic() + 2.0
        )

    canonical_endpoint = f"unix://{original_path}"
    assert authority["endpoint"] == canonical_endpoint
    assert authority["socket_path"] == str(original_path)
    info_calls = [command for command in calls if "info" in command]
    assert len(info_calls) == 2
    assert all(
        command[:3] == ["docker", "--host", canonical_endpoint]
        for command in info_calls
    )


def test_run_process_capped_reserves_kill_and_reap_within_timeout(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_popen = PROBE.subprocess.Popen
    processes: list[subprocess.Popen[bytes]] = []

    def recording_popen(*args: Any, **kwargs: Any) -> subprocess.Popen[bytes]:
        process = real_popen(*args, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(PROBE.subprocess, "Popen", recording_popen)
    timeout = 0.4
    started = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        PROBE._run_process_capped(
            [
                sys.executable, "-c",
                "import signal,time; "
                "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                "print('ready', flush=True); time.sleep(60)",
            ],
            timeout=timeout,
        )
    elapsed = time.monotonic() - started

    assert elapsed <= timeout + 0.1
    assert len(processes) == 1
    assert processes[0].poll() == -signal.SIGKILL


def test_terminate_and_reap_process_raises_for_unreaped_child() -> None:
    process = FakeProcess(always_timeout=True)
    started = time.monotonic()

    with pytest.raises(RuntimeError, match="could not be reaped"):
        PROBE._terminate_and_reap_process(
            process, deadline=time.monotonic() + 0.02
        )

    assert time.monotonic() - started <= 0.1
    assert process.terminated is True
    assert process.killed is True


def test_held_protocol_abort_uses_bounded_reap_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: list[tuple[object, float]] = []
    process = object()
    monkeypatch.setattr(PROBE.time, "monotonic", lambda: 100.0)
    monkeypatch.setattr(
        PROBE,
        "_terminate_and_reap_process",
        lambda candidate, *, deadline: observed.append(
            (candidate, deadline)
        ),
    )

    PROBE._abort_held_protocol_process(  # type: ignore[arg-type]
        process,
        cleanup_deadline=900.0,
    )
    assert observed == [
        (process, 100.0 + PROBE._PROTOCOL_FAILURE_REAP_SECONDS)
    ]

    observed.clear()
    PROBE._abort_held_protocol_process(  # type: ignore[arg-type]
        process,
        cleanup_deadline=100.25,
    )
    assert observed == [(process, 100.25)]


def test_compiler_evidence_requires_quiet_gcc13_x86_64_target() -> None:
    good_version = subprocess.CompletedProcess(
        ["gcc"], 0, "13.3.0\n", ""
    )
    good_target = subprocess.CompletedProcess(
        ["gcc"], 0, "x86_64-linux-gnu\n", ""
    )

    assert PROBE._validate_compiler_evidence(
        good_version, good_target
    ) == ("13.3.0", "x86_64-linux-gnu")
    bad_pairs = (
        (subprocess.CompletedProcess(["gcc"], 0, "14.1.0\n", ""), good_target),
        (subprocess.CompletedProcess(["gcc"], 0, "13.3.0\n", "warning"),
         good_target),
        (good_version,
         subprocess.CompletedProcess(["gcc"], 0, "aarch64-linux-gnu\n", "")),
        (good_version,
         subprocess.CompletedProcess(["gcc"], 0, "x86_64-apple-darwin\n", "")),
        (good_version,
         subprocess.CompletedProcess(
             ["gcc"], 0, "x86_64-linux-gnu\nextra\n", ""
         )),
    )
    for version, target in bad_pairs:
        with pytest.raises(PROBE.ProbeUnsupported):
            PROBE._validate_compiler_evidence(version, target)


def test_runtime_stderr_must_be_exactly_empty() -> None:
    PROBE._require_empty_runtime_stderr(b"")
    with pytest.raises(RuntimeError, match="emitted stderr"):
        PROBE._require_empty_runtime_stderr(b"warning\n")
    with pytest.raises(RuntimeError, match="exceeded cap"):
        PROBE._require_empty_runtime_stderr(b"x" * 4097)


def test_executable_seal_uses_one_safe_regular_fd(tmp_path: Path) -> None:
    executable = tmp_path / "probe"
    executable.write_bytes(b"bounded executable bytes")
    executable.chmod(0o755)

    first = PROBE._hash_private_executable(executable, seal=True)
    second = PROBE._hash_private_executable(executable)

    assert first == second
    assert executable.stat().st_mode & 0o777 == 0o555


def test_executable_seal_rejects_symlink_without_chmod_target(
        tmp_path: Path,
) -> None:
    victim = tmp_path / "victim"
    victim.write_bytes(b"do not chmod")
    victim.chmod(0o640)
    link = tmp_path / "probe"
    link.symlink_to(victim)

    with pytest.raises(OSError):
        PROBE._hash_private_executable(link, seal=True)
    assert victim.stat().st_mode & 0o777 == 0o640


def test_executable_seal_rejects_fifo_without_blocking(tmp_path: Path) -> None:
    fifo = tmp_path / "probe"
    os.mkfifo(fifo)

    with pytest.raises(RuntimeError, match="identity is unsafe"):
        PROBE._hash_private_executable(fifo, seal=True)


def test_empty_loader_cache_is_private_held_and_re_attested(
        tmp_path: Path,
) -> None:
    parent = tmp_path / "private"
    parent.mkdir(mode=0o700)
    parent.chmod(0o700)
    directory, path, descriptor, identity = (
        PROBE._create_private_empty_loader_cache(parent)
    )

    with PROBE._hold_private_empty_loader_cache(
            directory, path, descriptor, identity):
        assert path.read_bytes() == b""
        assert path.stat().st_mode & 0o777 == 0o400
        assert os.fstat(descriptor).st_ino == identity[1]

    with pytest.raises(OSError):
        os.fstat(descriptor)


def test_empty_loader_cache_rejects_named_identity_swap(
        tmp_path: Path,
) -> None:
    parent = tmp_path / "private"
    parent.mkdir(mode=0o700)
    parent.chmod(0o700)
    directory, path, descriptor, identity = (
        PROBE._create_private_empty_loader_cache(parent)
    )

    with pytest.raises(RuntimeError, match="identity is unsafe"):
        with PROBE._hold_private_empty_loader_cache(
                directory, path, descriptor, identity):
            path.unlink()
            path.write_bytes(b"")
            path.chmod(0o400)

    with pytest.raises(OSError):
        os.fstat(descriptor)


class FakeInput:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class FakeProcess:
    def __init__(
            self, *, timeout_once: bool = True, always_timeout: bool = False,
    ) -> None:
        self.stdin = FakeInput()
        self.timeout_once = timeout_once
        self.always_timeout = always_timeout
        self.waits = 0
        self.terminated = False
        self.killed = False
        self.returncode: int | None = None

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True

    def wait(self, timeout: float) -> int:
        assert timeout > 0
        self.waits += 1
        if self.always_timeout or (self.timeout_once and self.waits == 1):
            raise subprocess.TimeoutExpired("docker", timeout)
        self.returncode = -9 if self.killed else -15
        return self.returncode

    def kill(self) -> None:
        self.killed = True


def test_cleanup_fake_closes_kills_reaps_removes_and_proves_absence() -> None:
    process = FakeProcess()
    calls: list[list[str]] = []

    def runner(args: list[str], **kwargs: Any) -> SimpleNamespace:
        assert kwargs["capture_output"] is True
        assert kwargs["check"] is False
        calls.append(args)
        if "inspect" in args:
            return SimpleNamespace(
                returncode=0,
                stdout=f"{CONTAINER_ID}\t{OWNER_TOKEN}\n",
                stderr="",
            )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    absent = PROBE._cleanup_docker_process(
        process,
        "bounded-name",
        runner=runner,
        timeout=0.1,
        docker_prefix=DOCKER_PREFIX,
        owner_token=OWNER_TOKEN,
    )

    assert absent is True
    assert process.stdin.closed is True
    assert process.terminated is True
    assert process.killed is True
    assert process.waits == 2
    assert calls == [
        [
            *DOCKER_PREFIX, "inspect", "--type", "container", "--format",
            (
                "{{.Id}}\t{{index .Config.Labels \""
                + PROBE._OWNERSHIP_LABEL + "\"}}"
            ),
            "bounded-name",
        ],
        [*DOCKER_PREFIX, "rm", "-f", CONTAINER_ID],
        [
            *DOCKER_PREFIX, "ps", "-a", "--filter", "name=^/bounded-name$",
            "--format", "{{.Names}}",
        ],
        [
            *DOCKER_PREFIX, "ps", "-a", "--filter",
            f"label={PROBE._OWNERSHIP_LABEL}={OWNER_TOKEN}",
            "--format", "{{.ID}}",
        ],
    ]


def test_cleanup_fake_refuses_live_container_evidence() -> None:
    process = FakeProcess(timeout_once=False)

    def runner(args: list[str], **kwargs: Any) -> SimpleNamespace:
        del kwargs
        if "inspect" in args:
            return SimpleNamespace(returncode=1, stdout="", stderr="not found")
        return SimpleNamespace(
            returncode=0,
            stdout="still-live\n" if "ps" in args else "",
            stderr="",
        )

    assert PROBE._cleanup_docker_process(
        process,
        "still-live",
        runner=runner,
        timeout=0.1,
        docker_prefix=DOCKER_PREFIX,
        owner_token=OWNER_TOKEN,
    ) is False


def test_cleanup_fake_rechecks_async_auto_remove_before_failing() -> None:
    process = FakeProcess(timeout_once=False)
    owner_checks = 0

    def runner(args: list[str], **kwargs: Any) -> SimpleNamespace:
        nonlocal owner_checks
        del kwargs
        if "inspect" in args:
            return SimpleNamespace(
                returncode=1, stdout="", stderr="not found"
            )
        if any(str(part).startswith("label=") for part in args):
            owner_checks += 1
            return SimpleNamespace(
                returncode=0,
                stdout=(CONTAINER_ID[:12] + "\n" if owner_checks == 1 else ""),
                stderr="",
            )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    assert PROBE._cleanup_docker_process(
        process,
        "auto-removing",
        runner=runner,
        timeout=0.1,
        docker_prefix=DOCKER_PREFIX,
        owner_token=OWNER_TOKEN,
    ) is True
    assert owner_checks == 2


def test_cleanup_reserve_covers_abort_and_absence_convergence() -> None:
    assert PROBE._CLEANUP_RESERVE_SECONDS >= (
        PROBE._PROTOCOL_FAILURE_REAP_SECONDS
        + PROBE._CONTAINER_ABSENCE_POLL_SECONDS
    )


def test_cleanup_fake_does_not_treat_daemon_error_as_absence() -> None:
    process = FakeProcess(timeout_once=False)

    def runner(args: list[str], **kwargs: Any) -> SimpleNamespace:
        del kwargs
        if "inspect" in args:
            return SimpleNamespace(returncode=1, stdout="", stderr="not found")
        return SimpleNamespace(
            returncode=1 if "ps" in args else 0,
            stdout="",
            stderr="daemon error" if "ps" in args else "",
        )

    assert PROBE._cleanup_docker_process(
        process,
        "unknown-state",
        runner=runner,
        timeout=0.1,
        docker_prefix=DOCKER_PREFIX,
        owner_token=OWNER_TOKEN,
    ) is False


def test_cleanup_fake_second_wait_timeout_fails_closed_without_throwing() -> None:
    process = FakeProcess(always_timeout=True)

    def runner(args: list[str], **kwargs: Any) -> SimpleNamespace:
        del kwargs
        if "inspect" in args:
            return SimpleNamespace(returncode=1, stdout="", stderr="not found")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    assert PROBE._cleanup_docker_process(
        process,
        "unreaped-client",
        runner=runner,
        timeout=0.1,
        docker_prefix=DOCKER_PREFIX,
        owner_token=OWNER_TOKEN,
    ) is False
    assert process.terminated is True
    assert process.killed is True
    assert process.waits == 2


def test_name_conflict_never_removes_foreign_container(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []
    foreign_token = "d" * 32

    def fake_run(
            command: list[str], *, timeout: float, output_cap: int = 65536,
    ) -> subprocess.CompletedProcess[str]:
        assert timeout > 0
        assert output_cap > 0
        calls.append(command)
        if command[3] == "run":
            return subprocess.CompletedProcess(command, 125, "", "name conflict")
        if command[3] == "inspect":
            return subprocess.CompletedProcess(
                command, 0, f"{'d' * 64}\t{foreign_token}\n", ""
            )
        raise AssertionError(f"unsafe cleanup command: {command}")

    monkeypatch.setattr(PROBE, "_run_process_capped", fake_run)
    with pytest.raises(RuntimeError, match="remained live"):
        PROBE._run_docker(
            ["immutable-image", "/bin/true"],
            name="conflicted-name",
            timeout=1.0,
            cleanup_deadline=PROBE.time.monotonic() + 2.0,
            docker_prefix=DOCKER_PREFIX,
            owner_token=OWNER_TOKEN,
        )

    assert [command[3] for command in calls] == ["run", "inspect"]
    assert f"{PROBE._OWNERSHIP_LABEL}={OWNER_TOKEN}" in calls[0]
    assert all("rm" not in command for command in calls)


def test_cleanup_rejects_renamed_owned_container() -> None:
    calls: list[list[str]] = []

    def runner(args: list[str], **kwargs: Any) -> SimpleNamespace:
        del kwargs
        calls.append(args)
        if "inspect" in args:
            return SimpleNamespace(
                returncode=0,
                stdout=f"{CONTAINER_ID}\t{OWNER_TOKEN}\n",
                stderr="",
            )
        if "rm" in args:
            return SimpleNamespace(
                returncode=1, stdout="", stderr="rename race"
            )
        if any(str(part).startswith("label=") for part in args):
            return SimpleNamespace(
                returncode=0, stdout=CONTAINER_ID[:12] + "\n", stderr=""
            )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    assert PROBE._force_remove_and_check_absent(
        "renamed-owned",
        owner_token=OWNER_TOKEN,
        docker_prefix=DOCKER_PREFIX,
        runner=runner,
        deadline=PROBE.time.monotonic() + 1.0,
    ) is False

    assert [command[3] for command in calls] == [
        "inspect", "rm", "ps", "ps",
    ]
    assert calls[-2][-1] == "{{.Names}}"
    assert calls[-1][-1] == "{{.ID}}"


def test_cleanup_defers_cancellation_until_owned_container_is_removed() -> None:
    process = FakeProcess(timeout_once=False)
    calls: list[list[str]] = []
    interrupted = False

    def runner(args: list[str], **kwargs: Any) -> SimpleNamespace:
        nonlocal interrupted
        del kwargs
        calls.append(args)
        if "inspect" in args and not interrupted:
            interrupted = True
            raise KeyboardInterrupt
        if "inspect" in args:
            return SimpleNamespace(
                returncode=0,
                stdout=f"{CONTAINER_ID}\t{OWNER_TOKEN}\n",
                stderr="",
            )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    with pytest.raises(KeyboardInterrupt):
        PROBE._cleanup_docker_process(
            process,
            "cancelled-cleanup",
            runner=runner,
            timeout=0.2,
            docker_prefix=DOCKER_PREFIX,
            owner_token=OWNER_TOKEN,
        )

    assert [command[3] for command in calls] == [
        "inspect", "inspect", "rm", "ps", "ps",
    ]
    assert [*DOCKER_PREFIX, "rm", "-f", CONTAINER_ID] in calls


@pytest.mark.parametrize("cancel", (KeyboardInterrupt(), SystemExit(17)))
def test_run_docker_defers_cleanup_cancellation_until_absence_proof(
        cancel: BaseException, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []
    interrupted = False

    def fake_run(
            command: list[str], *, timeout: float, output_cap: int = 65536,
    ) -> subprocess.CompletedProcess[str]:
        nonlocal interrupted
        assert timeout > 0
        assert output_cap > 0
        calls.append(command)
        if command[3] == "run":
            return subprocess.CompletedProcess(command, 0, "", "")
        if command[3] == "inspect" and not interrupted:
            interrupted = True
            raise cancel
        if command[3] == "inspect":
            return subprocess.CompletedProcess(
                command, 0, f"{CONTAINER_ID}\t{OWNER_TOKEN}\n", ""
            )
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(PROBE, "_run_process_capped", fake_run)
    with pytest.raises(type(cancel)) as caught:
        PROBE._run_docker(
            ["immutable-image", "/bin/true"],
            name="cancelled-sync-cleanup",
            timeout=1.0,
            cleanup_deadline=PROBE.time.monotonic() + 2.0,
            docker_prefix=DOCKER_PREFIX,
            owner_token=OWNER_TOKEN,
        )

    assert caught.value is cancel
    assert [command[3] for command in calls] == [
        "run", "inspect", "inspect", "rm", "ps", "ps",
    ]
    assert [*DOCKER_PREFIX, "rm", "-f", CONTAINER_ID] in calls


def test_run_docker_re_raises_original_cancellation_after_absence_proof(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = KeyboardInterrupt()
    calls: list[list[str]] = []

    def fake_run(
            command: list[str], *, timeout: float, output_cap: int = 65536,
    ) -> subprocess.CompletedProcess[str]:
        assert timeout > 0
        assert output_cap > 0
        calls.append(command)
        if command[3] == "run":
            raise original
        if command[3] == "inspect":
            return subprocess.CompletedProcess(command, 1, "", "not found")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(PROBE, "_run_process_capped", fake_run)
    with pytest.raises(KeyboardInterrupt) as caught:
        PROBE._run_docker(
            ["immutable-image", "/bin/true"],
            name="original-cancel",
            timeout=1.0,
            cleanup_deadline=PROBE.time.monotonic() + 2.0,
            docker_prefix=DOCKER_PREFIX,
            owner_token=OWNER_TOKEN,
        )

    assert caught.value is original
    assert [command[3] for command in calls] == [
        "run", "inspect", "ps", "ps",
    ]


def test_cleanup_deadline_has_no_positive_floor_overrun() -> None:
    class SlowUnreapableProcess(FakeProcess):
        def wait(self, timeout: float) -> int:
            assert timeout > 0
            self.waits += 1
            time.sleep(timeout)
            raise subprocess.TimeoutExpired("docker", timeout)

    process = SlowUnreapableProcess(always_timeout=True)

    def runner(args: list[str], **kwargs: Any) -> SimpleNamespace:
        del kwargs
        if "inspect" in args:
            return SimpleNamespace(returncode=1, stdout="", stderr="not found")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    timeout = 0.06
    started = time.monotonic()
    assert PROBE._cleanup_docker_process(
        process,
        "hard-deadline",
        runner=runner,
        timeout=timeout,
        docker_prefix=DOCKER_PREFIX,
        owner_token=OWNER_TOKEN,
    ) is False

    assert time.monotonic() - started <= timeout + 0.05


def test_c_parent_contains_required_d0_lifecycle_and_no_authority_wiring() -> None:
    source = PROBE.PARENT_SOURCE
    for token in (
        "#if !defined(__linux__) || !defined(__x86_64__)",
        "SYS_pidfd_open",
        "SYS_pidfd_send_signal",
        "PTRACE_SEIZE",
        "PTRACE_O_EXITKILL",
        "PTRACE_O_TRACEEXEC",
        "PTRACE_EVENT_EXEC",
        "trusted_parent != 1",
        '"/proc/%ld/exe"',
        '"/proc/%ld/maps"',
        '"/proc/%ld/task"',
        '"/proc/%ld/fd"',
        "SHA256SUM_PATH",
        "kill_reap_absent",
        "MAX_ROUNDS 128U",
        "MAX_PAYLOAD_BYTES 1024U",
        "MAX_EXECUTABLE_BYTES 16777216",
    ):
        assert token in source
    assert "forced_edge_audit" not in SCRIPT.read_text(encoding="utf-8")
    assert "non_authoritative" in SCRIPT.read_text(encoding="utf-8")


def test_held_pipe_preserves_one_newline_frame_and_buffers_the_next() -> None:
    local, peer = socket.socketpair()
    with local, peer:
        transport = PROBE._HeldPipeTransport(local, local)
        peer.sendall(b"READY\tv1\nMAP\tv1\n")

        assert transport.read_line(time.monotonic() + 1.0) == b"READY\tv1\n"
        assert transport.read_line(time.monotonic() + 1.0) == b"MAP\tv1\n"
        transport.write(b"ABORT\tv1\n", time.monotonic() + 1.0)
        assert peer.recv(64) == b"ABORT\tv1\n"


def test_held_pipe_rejects_oversized_or_non_line_frames() -> None:
    local, peer = socket.socketpair()
    with local, peer:
        transport = PROBE._HeldPipeTransport(local, local)
        peer.sendall(b"x" * PROBE._HELD_MAX_FRAME_BYTES + b"\n")
        with pytest.raises(RuntimeError, match="exceeds cap"):
            transport.read_line(time.monotonic() + 1.0)
    local, peer = socket.socketpair()
    with local, peer:
        transport = PROBE._HeldPipeTransport(local, local)
        with pytest.raises(RuntimeError, match="write violates cap"):
            transport.write(b"missing-newline", time.monotonic() + 1.0)


def _write_block_stop_frame(rip: bytes) -> bytes:
    fields = [
        b"WRITE_BLOCK_STOP", b"v5d9r", b"0" * 32, b"1" * 64,
        b"0000000000000000", b"123", rip,
        *([b"1"] * 29),
    ]
    assert len(fields) == 36
    return b"\t".join(fields) + b"\n"


def test_held_pipe_reports_bounded_deterministic_write_stop_hotspots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(PROBE, "_HELD_HOTSPOT_UNIQUE_CAP", 2)
    monkeypatch.setattr(PROBE, "_HELD_HOTSPOT_TOP_COUNT", 2)
    local, peer = socket.socketpair()
    with local, peer:
        transport = PROBE._HeldPipeTransport(local, local)
        frames = [
            _write_block_stop_frame(b"4d07d0"),
            _write_block_stop_frame(b"42a821"),
            _write_block_stop_frame(b"4d07d0"),
            _write_block_stop_frame(b"500000"),
            _write_block_stop_frame(b"04d07d0"),
            b"MAP\tv5d9r\n",
        ]
        peer.sendall(b"".join(frames))
        assert [
            transport.read_line(time.monotonic() + 1.0)
            for _ in frames
        ] == frames
        assert transport.hotspot_summary() == (
            "held_write_stop_hotspots=total:4;tracked_unique:2;untracked:1;"
            "malformed:1;observer_error:none;top:4d07d0:2,42a821:1;"
            "modes:none"
        )


def test_held_pipe_correlates_hotspot_resume_modes() -> None:
    local, peer = socket.socketpair()
    with local, peer:
        transport = PROBE._HeldPipeTransport(local, local)
        stop = _write_block_stop_frame(b"4d07d0")
        peer.sendall(stop)
        assert transport.read_line(time.monotonic() + 1.0) == stop
        response = b"\t".join([
            b"WRITE_BLOCK_RESPONSE", b"v5d9r", b"0" * 32, b"1" * 64,
            b"0000000000000001", b"single_step",
            b"4d07d0", b"4d07d1", b"2" * 64, b"3" * 64,
            b"4" * 64, b"00",
        ]) + b"\n"
        transport.write(response, time.monotonic() + 1.0)
        assert peer.recv(len(response)) == response
        assert transport.hotspot_summary() == (
            "held_write_stop_hotspots=total:1;tracked_unique:1;untracked:0;"
            "malformed:0;observer_error:none;top:4d07d0:1;"
            "modes:4d07d0/single_step:1"
        )


def test_held_pipe_does_not_count_unsent_resume_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    local, peer = socket.socketpair()
    with local, peer:
        transport = PROBE._HeldPipeTransport(local, local)
        stop = _write_block_stop_frame(b"4d07d0")
        peer.sendall(stop)
        assert transport.read_line(time.monotonic() + 1.0) == stop
        response = b"\t".join([
            b"WRITE_BLOCK_RESPONSE", b"v5d9r", b"0" * 32, b"1" * 64,
            b"0000000000000001", b"single_step",
            b"4d07d0", b"4d07d1", b"2" * 64, b"3" * 64,
            b"4" * 64, b"00",
        ]) + b"\n"

        def fail_write(_fd: int, _payload: bytes) -> int:
            raise OSError("injected write failure")

        monkeypatch.setattr(PROBE.os, "write", fail_write)
        with pytest.raises(OSError, match="injected write failure"):
            transport.write(response, time.monotonic() + 1.0)
        assert transport.hotspot_summary() == (
            "held_write_stop_hotspots=total:1;tracked_unique:1;untracked:0;"
            "malformed:0;observer_error:none;top:4d07d0:1;modes:none"
        )


def test_held_pipe_rejects_resume_mode_for_different_stop() -> None:
    local, peer = socket.socketpair()
    with local, peer:
        transport = PROBE._HeldPipeTransport(local, local)
        stop = _write_block_stop_frame(b"4d07d0")
        peer.sendall(stop)
        assert transport.read_line(time.monotonic() + 1.0) == stop
        response = b"\t".join([
            b"WRITE_BLOCK_RESPONSE", b"v5d9r", b"0" * 32, b"1" * 64,
            b"0000000000000001", b"single_step",
            b"4d07d1", b"4d07d2", b"2" * 64, b"3" * 64,
            b"4" * 64, b"00",
        ]) + b"\n"
        transport.write(response, time.monotonic() + 1.0)
        assert peer.recv(len(response)) == response
        assert transport.hotspot_summary() == (
            "held_write_stop_hotspots=total:1;tracked_unique:1;untracked:0;"
            "malformed:1;observer_error:none;top:4d07d0:1;modes:none"
        )


def test_held_pipe_bounds_resume_modes_to_tracked_hotspots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(PROBE, "_HELD_HOTSPOT_UNIQUE_CAP", 1)
    local, peer = socket.socketpair()
    with local, peer:
        transport = PROBE._HeldPipeTransport(local, local)
        for rip in (b"4d07d0", b"4d07d1"):
            stop = _write_block_stop_frame(rip)
            peer.sendall(stop)
            assert transport.read_line(time.monotonic() + 1.0) == stop
            response = b"\t".join([
                b"WRITE_BLOCK_RESPONSE", b"v5d9r", b"0" * 32, b"1" * 64,
                b"0000000000000001", b"single_step",
                rip, b"4d07d2", b"2" * 64, b"3" * 64,
                b"4" * 64, b"00",
            ]) + b"\n"
            transport.write(response, time.monotonic() + 1.0)
            assert peer.recv(len(response)) == response
        assert transport.hotspot_summary() == (
            "held_write_stop_hotspots=total:2;tracked_unique:1;untracked:1;"
            "malformed:0;observer_error:none;top:4d07d0:1;"
            "modes:4d07d0/single_step:1"
        )


def test_held_pipe_binds_resume_mode_to_stop_session() -> None:
    local, peer = socket.socketpair()
    with local, peer:
        transport = PROBE._HeldPipeTransport(local, local)
        stop = _write_block_stop_frame(b"4d07d0")
        peer.sendall(stop)
        assert transport.read_line(time.monotonic() + 1.0) == stop
        response = b"\t".join([
            b"WRITE_BLOCK_RESPONSE", b"v5d9r", b"f" * 32, b"1" * 64,
            b"0000000000000001", b"single_step",
            b"4d07d0", b"4d07d1", b"2" * 64, b"3" * 64,
            b"4" * 64, b"00",
        ]) + b"\n"
        transport.write(response, time.monotonic() + 1.0)
        assert peer.recv(len(response)) == response
        assert transport.hotspot_summary() == (
            "held_write_stop_hotspots=total:1;tracked_unique:1;untracked:0;"
            "malformed:1;observer_error:none;top:4d07d0:1;modes:none"
        )


def test_held_runtime_owner_cleans_transport_setup_fault_and_preserves_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fault = OSError("injected fileno fault")

    class BadPipe:
        def fileno(self) -> int:
            raise fault

    process = SimpleNamespace(
        stdin=BadPipe(),
        stdout=BadPipe(),
        stderr=BadPipe(),
    )
    launched: list[tuple[list[str], dict[str, Any]]] = []
    cleanups: list[tuple[Any, ...]] = []

    def popen(command: list[str], **kwargs: Any) -> Any:
        launched.append((command, kwargs))
        return process

    def cleanup(value: Any, name: str, **kwargs: Any) -> bool:
        cleanups.append((value, name, kwargs))
        return True

    monkeypatch.setattr(PROBE.subprocess, "Popen", popen)
    monkeypatch.setattr(PROBE, "_cleanup_docker_process", cleanup)
    cleanup_deadline = time.monotonic() + 1.0

    with pytest.raises(OSError, match="fileno fault") as caught:
        with PROBE._owned_held_runtime_process(
            ["docker", "run"],
            container_name="held-setup-fault",
            cleanup_deadline=cleanup_deadline,
            docker_prefix=DOCKER_PREFIX,
            owner_token=OWNER_TOKEN,
        ) as owned:
            PROBE._HeldPipeTransport(owned.stdout, owned.stdin)

    assert caught.value is fault
    assert launched[0][0] == ["docker", "run"]
    assert launched[0][1]["stdin"] is subprocess.PIPE
    assert len(cleanups) == 1
    value, name, kwargs = cleanups[0]
    assert value is process
    assert name == "held-setup-fault"
    assert kwargs == {
        "timeout": PROBE._CLEANUP_RESERVE_SECONDS,
        "cleanup_deadline": cleanup_deadline,
        "docker_prefix": list(DOCKER_PREFIX),
        "owner_token": OWNER_TOKEN,
    }


def test_held_runtime_owner_defers_pre_protocol_cancellation_until_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = SimpleNamespace(stdin=None, stdout=None, stderr=None)
    cancellation = KeyboardInterrupt("injected cancellation")
    cleanups: list[Any] = []
    monkeypatch.setattr(
        PROBE.subprocess,
        "Popen",
        lambda *_args, **_kwargs: process,
    )
    monkeypatch.setattr(
        PROBE,
        "_cleanup_docker_process",
        lambda value, *_args, **_kwargs: cleanups.append(value) or True,
    )

    with pytest.raises(KeyboardInterrupt) as caught:
        with PROBE._owned_held_runtime_process(
            ["docker", "run"],
            container_name="held-setup-cancel",
            cleanup_deadline=time.monotonic() + 1.0,
            docker_prefix=DOCKER_PREFIX,
            owner_token=OWNER_TOKEN,
        ):
            raise cancellation

    assert caught.value is cancellation
    assert cleanups == [process]


def test_held_parent_source_pins_trace_snapshot_and_cleanup_contract() -> None:
    source = PROBE.HELD_PARENT_SOURCE
    for token in (
        '#define PROTOCOL_VERSION "v3c1"',
        '#define APP_PATH "/sbx/app"',
        '#define LAUNCHER_PATH "/sbx/launcher"',
        '#define LOADER_CACHE_PATH "/etc/ld.so.cache"',
        "#define CANDIDATE_UID 65534U",
        "#define CANDIDATE_GID 65534U",
        "SETUP_CAP_MASK",
        "PARENT_CAP_MASK",
        "CAP_CHECKPOINT_RESTORE",
        "PTRACE_SEIZE",
        "PTRACE_O_EXITKILL",
        "PTRACE_O_TRACEEXEC",
        "PTRACE_O_TRACECLONE",
        "PTRACE_O_TRACEFORK",
        "PTRACE_O_TRACEVFORK",
        "PTRACE_O_TRACEVFORKDONE",
        "PTRACE_O_TRACEEXIT",
        "PTRACE_O_TRACESECCOMP",
        "PTRACE_O_TRACESYSGOOD",
        "PR_SET_DUMPABLE, 0",
        "PTRACE_EVENT_EXEC",
        "TRAP_HWBKPT",
        "u_debugreg[0]",
        "NT_X86_SHSTK",
        "PTRACE_GETREGSET",
        "shadow_stack_status_locked",
        "PTRACE_SINGLEBLOCK",
        "require_live_e8_call",
        "information.si_code != TRAP_TRACE",
        "close(STDIN_FILENO)",
        "close(STDOUT_FILENO)",
        "close(STDERR_FILENO)",
        'send_frame(wire, "SNAP_BEGIN"',
        'send_frame(wire, "PARENT_CRED"',
        'send_frame(&wire, "OUTER_CALL"',
        'send_frame(wire, "CRED"',
        'send_frame(wire, "MAP"',
        'send_frame(wire, "TID"',
        'send_frame(wire, "FD"',
        'send_frame(wire, "SNAP_END"',
        'strcmp(fields[0], "READ")',
        'strcmp(fields[0], "TRUSTED_CALL")',
        'strcmp(fields[0], "SINGLEBLOCK")',
        'strcmp(fields[0], "FINISH")',
        'strcmp(fields[0], "ABORT")',
        "MAX_MEMORY_READ 4096U",
        "kill_reap_absent",
        "reap_killed_tracee",
        "drain_waitable_tracees",
        "cleanup_deadline_ns",
        "wire.cleanup_deadline_ns = wire.deadline_ns + UINT64_C(1000000000)",
        "pidfd_signal",
        "pipe2(credential_gate, O_CLOEXEC)",
        "drop_bounding_except(0U)",
        "drop_bounding_except(PARENT_CAP_MASK)",
        "set_capability_mask(PARENT_CAP_MASK)",
        "hold_empty_loader_cache(",
        "O_RDONLY | O_CLOEXEC | O_NOFOLLOW",
        "loader_cache_device, loader_cache_inode",
        '#define CANDIDATE_ENV_GLIBC',
        '#define CANDIDATE_ENV_LSAN',
        '"/proc/%ld/environ"',
        "require_exact_candidate_environment(child)",
        "execve(LAUNCHER_PATH, launcher_arguments, candidate_environment)",
        "setresgid(",
        "setresuid(",
        "require_credential_boundary(child, parent_filters)",
        "memset(line, 0, sizeof(line))",
        "ABORT is deliberately terminal and has no response frame",
    ):
        assert token in source
    assert "information.si_code < TRAP_BRKPT" not in source
    assert "information.si_code > TRAP_PERF" not in source
    assert source.count("wire->cleanup_deadline_ns, &pidfd_kill") == 3
    assert source.count("&proc_absent, &drained_to_echild") == 3
    assert "unsafe_cleanup(child, pidfd, wire.cleanup_deadline_ns)" in source
    assert "STDIN_FILENO, line, MAX_FRAME_BYTES + 1U,\n            wire->deadline_ns" in source
    abort_branch = source.split(
        'if (strcmp(fields[0], "ABORT") == 0)', 1
    )[1].split("return -1;", 1)[0]
    assert "send_frame" not in abort_branch
    cleanup_branch = source.split(
        "static int unsafe_cleanup(pid_t child, int pidfd", 1
    )[1].split("static int run_command_loop", 1)[0]
    assert cleanup_branch.index("pidfd_signal(pidfd, SIGKILL)") < (
        cleanup_branch.index("PTRACE_CONT")
    ) < cleanup_branch.index("reap_killed_tracee(child, deadline_ns)")
    assert "(void *)(uintptr_t)SIGKILL" in cleanup_branch
    assert cleanup_branch.index("reap_killed_tracee(child, deadline_ns)") < (
        cleanup_branch.index("drain_waitable_tracees(deadline_ns)")
    )
    drain_branch = source.split(
        "static int drain_waitable_tracees(uint64_t deadline_ns)", 1
    )[1].split("static int kill_reap_absent", 1)[0]
    assert "waitpid(-1, &status, __WALL | WNOHANG)" in drain_branch
    assert "errno == ECHILD" in drain_branch
    assert drain_branch.index("kill(waited, SIGKILL)") < drain_branch.index(
        "PTRACE_CONT"
    )
    caller_phase = source.split('phase = "caller-breakpoint";', 1)[1].split(
        'phase = "call-breakpoint";', 1
    )[0]
    assert caller_phase.index("require_live_e8_call") < caller_phase.index(
        "PTRACE_SINGLEBLOCK"
    )
    assert caller_phase.count("caller_return_rip") >= 2
    assert source.count("install_call_breakpoint(child,") == 2
    assert "forced_edge_audit" not in source
    candidate_branch = source.split("if (child == 0)", 1)[1].split(
        "tracee_live = 1", 1
    )[0]
    assert candidate_branch.count("arm_parent_death()") == 3
    assert candidate_branch.index("drop_bounding_except(0U)") < (
        candidate_branch.index("setresgid(")
    ) < candidate_branch.index("setresuid(")
    assert candidate_branch.index("CANDIDATE_ENV_GLIBC") < (
        candidate_branch.index("CANDIDATE_ENV_LSAN")
    ) < candidate_branch.index(
        "execve(LAUNCHER_PATH, launcher_arguments, candidate_environment)"
    )
    script = SCRIPT.read_text(encoding="utf-8")
    old_probe, held_probe = script.split("def run_held_trace(", 1)
    for fixed_environment in (
        "GLIBC_TUNABLES=glibc.cpu.hwcaps=SHSTK",
        "LSAN_OPTIONS=detect_leaks=0",
    ):
        assert fixed_environment in source
        assert f'"-e", "{fixed_environment}"' not in held_probe
    for runtime_flag in (
        '"--cap-add=DAC_READ_SEARCH"',
        '"--cap-add=KILL"',
        '"--cap-add=SETGID"',
        '"--cap-add=SETUID"',
        '"--cap-add=SETPCAP"',
        '"--cap-add=SYS_PTRACE"',
        '"-u", "0:0"',
    ):
        assert runtime_flag in held_probe
    assert old_probe.count('"--cap-add=SYS_PTRACE"') == 1
    assert '"--cap-add=DAC_READ_SEARCH"' not in old_probe
    assert '"--cap-add=KILL"' not in old_probe
    assert '"--cap-add=CHECKPOINT_RESTORE"' not in old_probe
    assert 'if live_object_policy is not None' in held_probe
    assert '"-u", "65534:65534"' in old_probe
    assert 'f"{loader_cache_path}:/etc/ld.so.cache:ro"' in held_probe
    assert "argc != 16" in source
    assert "parse_hex_u64(argv[14]" in source
    assert "parse_hex_u64(argv[15]" in source
    assert "(void)close(loader_cache_fd)" in source
    assert "execl(LAUNCHER_PATH" not in source
    assert '"-e",' not in held_probe
    assert source.count("require_exact_candidate_environment(child)") == 12
    environment_check = source.split(
        "static int require_exact_candidate_environment", 1
    )[1].split("static int set_capability_mask", 1)[0]
    for bounded_check in (
        "used < sizeof(bytes)",
        "sizeof(bytes) - used",
        "used != expected_size",
        "sizeof(CANDIDATE_ENV_GLIBC)",
        "sizeof(CANDIDATE_ENV_LSAN)",
    ):
        assert bounded_check in environment_check
    snapshot_source = source.split("static int emit_snapshot(", 1)[1].split(
        "static int pidfd_signal(", 1
    )[0]
    assert "require_exact_candidate_environment(child)" in snapshot_source


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc unavailable")
def test_held_parent_source_is_strict_c_warning_clean() -> None:
    result = subprocess.run(
        [
            "gcc", "-x", "c", "-std=c11", "-Wall", "-Wextra",
            "-Werror", "-pedantic", "-O2", "-fno-omit-frame-pointer",
            "-fsyntax-only", "-",
        ],
        input=PROBE.HELD_PARENT_SOURCE,
        text=True,
        capture_output=True,
        check=False,
        timeout=10.0,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert result.stderr == ""

def _phase1d4_policy_plan() -> SimpleNamespace:
    from strict_c_pipeline.src.verification.forward_edge_live_object_policy import (
        make_phase1d4_safe_fixture_live_object_policy,
    )

    policy = make_phase1d4_safe_fixture_live_object_policy()
    return SimpleNamespace(
        live_object_policy=policy,
        runtime_app_path=policy.root_path,
        elf_sha256=policy.manifest.objects[0].sha256,
    )


def _phase1d5_eager_policy_plan() -> SimpleNamespace:
    from strict_c_pipeline.src.verification.forward_edge_live_object_policy import (
        make_phase1d5_eager_safe_fixture_live_object_policy,
    )

    policy = make_phase1d5_eager_safe_fixture_live_object_policy()
    return SimpleNamespace(
        live_object_policy=policy,
        runtime_app_path=policy.root_path,
        elf_sha256=policy.manifest.objects[0].sha256,
    )


def _phase1d5_eager_ordered_policy_plan() -> SimpleNamespace:
    from strict_c_pipeline.src.verification.forward_edge_ordered_startup import (
        make_phase1d5_eager_safe_fixture_ordered_startup_policy,
    )

    plan = _phase1d5_eager_policy_plan()
    startup = make_phase1d5_eager_safe_fixture_ordered_startup_policy()
    plan.caller_rip = startup.caller_rip
    plan.ordered_startup_policy = startup
    plan.max_steps = 1
    plan.max_attested_bytes = 4096
    plan.max_attested_instructions = 16
    return plan


def _phase1d5_confined_eager_ordered_policy_plan() -> SimpleNamespace:
    from strict_c_pipeline.src.verification.forward_edge_live_object_policy import (
        make_phase1d5_confined_eager_safe_fixture_live_object_policy,
    )
    from strict_c_pipeline.src.verification.forward_edge_ordered_startup import (
        make_phase1d5_confined_eager_safe_fixture_ordered_startup_policy,
    )

    policy = make_phase1d5_confined_eager_safe_fixture_live_object_policy()
    startup = make_phase1d5_confined_eager_safe_fixture_ordered_startup_policy()
    return SimpleNamespace(
        live_object_policy=policy,
        ordered_startup_policy=startup,
        runtime_app_path=policy.root_path,
        elf_sha256=policy.manifest.objects[0].sha256,
        caller_rip=startup.caller_rip,
        max_steps=1,
        max_attested_bytes=4096,
        max_attested_instructions=16,
    )


def _phase1d5_policy_plan() -> SimpleNamespace:
    from strict_c_pipeline.src.verification.forward_edge_ordered_startup import (
        make_phase1d5_safe_fixture_ordered_startup_policy,
    )

    plan = _phase1d4_policy_plan()
    startup = make_phase1d5_safe_fixture_ordered_startup_policy()
    plan.caller_rip = startup.caller_rip
    plan.ordered_startup_policy = startup
    plan.max_steps = 1
    plan.max_attested_bytes = 4096
    plan.max_attested_instructions = 16
    return plan


def test_decoder_wire_budget_rejects_individually_legal_max_shape() -> None:
    cap = PROBE._LIVE_TRANSPORT_MAX_MEMORY_BYTES

    assert PROBE._decoder_wire_upper_bound(
        object_bytes=cap,
        memory_bytes=cap,
        max_steps=1,
    ) > PROBE._LIVE_TRANSPORT_MAX_WIRE_BYTES


def test_safe_fixture_decoder_wire_budget_fits_before_launch() -> None:
    plan = _phase1d5_policy_plan()

    upper_bound = PROBE._validate_decoder_wire_budget(
        plan, plan.live_object_policy
    )

    assert 0 < upper_bound <= PROBE._LIVE_TRANSPORT_MAX_WIRE_BYTES


def test_asan_write_wire_budget_charges_every_bounded_exchange() -> None:
    plan = _phase1d5_policy_plan()

    ordinary = PROBE._validate_decoder_wire_budget(
        plan, plan.live_object_policy
    )
    asan = PROBE._validate_decoder_wire_budget(
        plan,
        plan.live_object_policy,
        asan_write_protocol_enabled=True,
    )

    assert asan - ordinary == (
        PROBE._LIVE_TRANSPORT_MAX_ASAN_WRITE_STOPS
        * PROBE._LIVE_TRANSPORT_MAX_ASAN_WRITE_EXCHANGE_BYTES
    )
    assert asan <= PROBE._LIVE_TRANSPORT_MAX_ASAN_WRITE_WIRE_BYTES


def _complete_wire_policy(
        span_sizes: tuple[int, ...] = (64, 32),
) -> object:
    return SimpleNamespace(
        complete_decoder_graph=True,
        decoder_spans=tuple(
            SimpleNamespace(size=size) for size in span_sizes
        ),
    )


def test_collector_step_bound_uses_authenticated_instruction_capacity() -> None:
    assert PROBE._bounded_collector_steps(2) == 2


@pytest.mark.parametrize(
    (
        "startup_syscall_enabled",
        "zero_syscall_session_enabled",
        "current_run_pre_root_bound",
        "wire",
    ),
    (
        (False, False, False, "v5d8d"),
        (True, False, False, "v5d8e"),
        (False, True, False, "v5d8f"),
        (False, True, True, "v5d8g"),
    ),
)
def test_complete_graph_result_identity_binds_capacity_schema_not_wire(
    startup_syscall_enabled: bool,
    zero_syscall_session_enabled: bool,
    current_run_pre_root_bound: bool,
    wire: str,
) -> None:
    schema, backend = PROBE._complete_graph_result_identity(
        startup_syscall_enabled,
        zero_syscall_session_enabled,
        current_run_pre_root_bound,
    )

    assert schema == (
        f"forward-edge-held-trace-capability-phase1d5d8i0-{wire}"
    )
    assert backend == (
        f"linux-ptrace-held-phase1d5d8i0-capacity-x86_64-{wire}"
    )
    with pytest.raises(ValueError, match="exactly bool"):
        PROBE._complete_graph_result_identity(1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="exclusive bool"):
        PROBE._complete_graph_result_identity(True, True)
    with pytest.raises(ValueError, match="bound bool"):
        PROBE._complete_graph_result_identity(False, False, True)


def test_typed_collector_result_identity_is_isolated_from_legacy_i0() -> None:
    assert PROBE._typed_collector_result_identity() == (
        "forward-edge-held-trace-capability-phase1d5d8i4c-v5d8h",
        "linux-ptrace-held-phase1d5d8i4c-typed-collector-x86_64-v5d8h",
    )


def test_validated_collector_capacity_reuses_one_policy_validation(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    from strict_c_pipeline.src.verification import forward_edge_live_decoder

    class Graph:
        instruction_count = 2

        def canonical_payload(self, _deadline: float | None = None) -> object:
            pytest.fail("collector capacity repeated complete-graph validation")

    class Policy:
        complete_decoder_graph = True
        _complete_graph = Graph()

    policy = Policy()
    calls: list[tuple[object, object, float | None]] = []

    def validate(
            plan: object,
            supplied: object,
            deadline: float | None,
    ) -> object:
        calls.append((plan, supplied, deadline))
        return policy

    monkeypatch.setattr(forward_edge_live_decoder, "CompleteDecoderGraph", Graph)
    monkeypatch.setattr(PROBE, "_validated_live_decoder_policy", validate)
    def budget(
            _plan: object,
            _object_policy: object,
            _policy: object,
            steps: int,
            *,
            repeated_blocks_allowed: bool = False,
    ) -> int:
        assert repeated_blocks_allowed is True
        if steps > 1_234:
            raise ValueError("decoder memory reads exceed transport byte capacity")
        return steps

    monkeypatch.setattr(PROBE, "_validate_decoder_wire_budget", budget)
    supplied_plan = SimpleNamespace(live_object_policy=object())
    supplied_policy = object()

    observed_policy, steps = (
        PROBE._validated_live_decoder_policy_with_capacity(
            supplied_plan,
            supplied_policy,
            123.0,
        )
    )

    assert observed_policy is policy
    assert steps == 2
    assert calls == [(supplied_plan, supplied_policy, 123.0)]

    calls.clear()
    repeated_policy, repeated_steps = (
        PROBE._validated_live_decoder_policy_with_capacity(
            supplied_plan,
            supplied_policy,
            124.0,
            repeated_blocks_allowed=True,
        )
    )
    assert repeated_policy is policy
    assert repeated_steps == 1_234
    assert calls == [(supplied_plan, supplied_policy, 124.0)]

    with pytest.raises(ValueError, match="exactly bool"):
        PROBE._validated_live_decoder_policy_with_capacity(
            supplied_plan,
            supplied_policy,
            repeated_blocks_allowed=1,  # type: ignore[arg-type]
        )


def test_collector_step_bound_accepts_cap_and_rejects_cap_plus_one() -> None:
    from strict_c_pipeline.src.verification import forward_edge_live_decoder
    from strict_c_pipeline.src.verification import forward_edge_live_transport
    from strict_c_pipeline.src.verification import forward_edge_runtime_block_index

    cap = PROBE._LIVE_TRANSPORT_MAX_TRACE_STEPS

    assert cap == forward_edge_live_transport._MAX_TRACE_STEPS
    assert cap == forward_edge_live_decoder.MAX_DECODED_INSTRUCTIONS
    assert (
        PROBE._LIVE_TRANSPORT_MAX_BLOCK_BYTES
        == forward_edge_runtime_block_index.MAX_BLOCK_BYTES
        == forward_edge_live_transport._MAX_READ_BYTES
    )
    assert PROBE._bounded_collector_steps(cap) == cap
    with pytest.raises(ValueError, match="trace step cap"):
        PROBE._bounded_collector_steps(cap + 1)
    with pytest.raises(ValueError, match="wire-budget inputs"):
        PROBE._decoder_wire_upper_bound(
            object_bytes=0,
            memory_bytes=0,
            max_steps=1,
            collector_steps=cap + 1,
        )


@pytest.mark.parametrize(
    "public_count",
    (True, 0, PROBE._LIVE_TRANSPORT_MAX_TRACE_STEPS + 1),
)
def test_collector_step_bound_rejects_hostile_stale_counts(
        public_count: object,
) -> None:
    with pytest.raises(ValueError, match="instruction count is stale"):
        PROBE._bounded_collector_steps(public_count)


def test_complete_decoder_wire_budget_charges_collector_path() -> None:
    plan = _phase1d5_policy_plan()
    graphless = PROBE._validate_decoder_wire_budget(
        plan, plan.live_object_policy
    )
    complete = PROBE._validate_decoder_wire_budget(
        plan,
        plan.live_object_policy,
        _complete_wire_policy(),
        2,
    )

    assert graphless < complete <= PROBE._LIVE_TRANSPORT_MAX_WIRE_BYTES


def test_large_dense_decoder_span_uses_instruction_not_byte_step_bound() -> None:
    plan = _phase1d5_policy_plan()
    policy = _complete_wire_policy((17_530,))

    upper_bound = PROBE._validate_decoder_wire_budget(
        plan,
        plan.live_object_policy,
        policy,
        2,
    )

    assert upper_bound <= PROBE._LIVE_TRANSPORT_MAX_WIRE_BYTES


def test_repeated_collector_charges_one_maximum_block_per_step() -> None:
    plan = _phase1d5_policy_plan()
    policy = _complete_wire_policy((1,))
    ordinary = PROBE._validate_decoder_wire_budget(
        plan,
        plan.live_object_policy,
        policy,
        2,
    )
    repeated = PROBE._validate_decoder_wire_budget(
        plan,
        plan.live_object_policy,
        policy,
        2,
        repeated_blocks_allowed=True,
    )

    assert ordinary < repeated <= PROBE._LIVE_TRANSPORT_MAX_WIRE_BYTES
    with pytest.raises(ValueError, match="memory reads.*capacity"):
        PROBE._validate_decoder_wire_budget(
            plan,
            plan.live_object_policy,
            policy,
            PROBE._LIVE_TRANSPORT_MAX_TRACE_STEPS,
            repeated_blocks_allowed=True,
        )


def test_genuine_collector_instruction_cap_still_hits_wire_cap() -> None:
    plan = _phase1d5_policy_plan()
    cap = PROBE._LIVE_TRANSPORT_MAX_TRACE_STEPS

    with pytest.raises(ValueError, match="wire capacity"):
        PROBE._validate_decoder_wire_budget(
            plan,
            plan.live_object_policy,
            _complete_wire_policy((1,)),
            cap,
        )


def test_held_parent_renderer_preserves_v3_and_rejects_unminted_policy() -> None:
    legacy = SimpleNamespace(
        live_object_policy=None,
        runtime_app_path="/sbx/app",
        elf_sha256="a" * 64,
    )
    assert PROBE._render_held_parent_source(legacy) == PROBE.HELD_PARENT_SOURCE

    malformed = SimpleNamespace(
        live_object_policy=object(),
        runtime_app_path="/sbx/app",
        elf_sha256="a" * 64,
    )
    with pytest.raises(ValueError, match="wrong exact type"):
        PROBE._render_held_parent_source(malformed)

    plan = _phase1d4_policy_plan()
    plan.runtime_app_path = "/wrong/app"
    with pytest.raises(ValueError, match="does not bind"):
        PROBE._render_held_parent_source(plan)


def test_rendered_phase1d4_parent_pins_bounded_held_evidence_contract() -> None:
    plan = _phase1d4_policy_plan()
    policy = plan.live_object_policy
    source = PROBE._render_held_parent_source(plan)

    for token in (
        '#define LIVE_OBJECT_POLICY_ENABLED 1',
        '#define PROTOCOL_VERSION "v4c1"',
        f'#define POLICY_OBJECT_COUNT {len(policy.manifest.objects)}U',
        policy.expected_closure_sha256,
        policy.expected_kernel_policy_sha256,
        policy.policy_sha256,
        "MAX_POLICY_OBJECTS 64U",
        "MAX_POLICY_OBJECT_BYTES 67108864U",
        "MAX_MAP_HASH_BYTES 536870912U",
        "OBJECT_POLICY_CAP_MASK",
        "O_RDONLY | O_CLOEXEC | O_NOFOLLOW",
        "open(map_path, O_RDONLY | O_CLOEXEC)",
        'send_frame(wire, "OBJ_BEGIN"',
        'send_frame(wire, "HELD_OBJECT"',
        'send_frame(wire, "OBJECT_MAP"',
        'send_frame(wire, "OBJ_END"',
        'strcmp(fields[0], "READ_OBJECT")',
        'send_frame(wire, "OBJECT_MEM"',
            "offset > POLICY_OBJECTS[object_index].size",
            "size > POLICY_OBJECTS[object_index].size - offset",
        "reattest_held_object_evidence(",
        "sha256_fd(descriptor, digest, deadline_ns)",
        "same_file_stat(&before, &after)",
        "descriptor_is_unique(",
        "close_held_object_evidence(&object_evidence)",
    ):
        assert token in source
    for item in policy.manifest.objects:
        assert item.canonical_path in source
        assert source.count(item.sha256) >= 1

    evidence = source.split('phase = "initial-evidence";', 1)[1].split(
        'phase = "command-loop";', 1
    )[0]
    snapshot_a = evidence.index(
        'emit_snapshot(\n                &wire, child, "a"'
    )
    object_evidence = evidence.index("collect_and_emit_object_evidence(")
    snapshot_b = evidence.index(
        'emit_snapshot(\n                &wire, child, "b"'
    )
    assert snapshot_a < object_evidence < snapshot_b
    assert "PTRACE_CONT" not in evidence
    assert "PTRACE_SINGLEBLOCK" not in evidence

    trusted_call = source.split(
        'if (strcmp(fields[0], "TRUSTED_CALL") == 0)', 1
    )[1].split('if (strcmp(fields[0], "SINGLEBLOCK") == 0)', 1)[0]
    assert trusted_call.index("reattest_held_object_evidence(") < (
        trusted_call.index("PTRACE_SINGLEBLOCK")
    )
    cleanup = source.split("cleanup:\n", 1)[-1]
    assert cleanup.index("unsafe_cleanup(") < cleanup.index(
        "close_held_object_evidence(&object_evidence)"
    )


def test_eager_renderer_is_exact_and_preserves_historical_source_bytes() -> None:
    historical = PROBE._render_held_parent_source(_phase1d4_policy_plan())
    eager_plan = _phase1d5_eager_policy_plan()
    eager = PROBE._render_held_parent_source(eager_plan)

    assert hashlib.sha256(historical.encode("utf-8")).hexdigest() == (
        "67b309b1f26e35ef23f5b671aa43c3555ea53d83c13734b19d725c91a273010a"
    )
    assert eager != historical
    assert eager.count("#define CANDIDATE_ENV_BIND_NOW") == 1
    assert eager.count('"LD_BIND_NOW=1"') == 1
    assert eager.count("(char *)CANDIDATE_ENV_BIND_NOW") == 1
    assert eager.count("sizeof(CANDIDATE_ENV_BIND_NOW)") == 8
    assert eager.index("CANDIDATE_ENV_GLIBC") < eager.index(
        "CANDIDATE_ENV_BIND_NOW"
    ) < eager.index("CANDIDATE_ENV_LSAN")
    environment_array = eager.split(
        "char *const candidate_environment[] = {", 1
    )[1].split("};", 1)[0]
    assert environment_array.index("CANDIDATE_ENV_GLIBC") < (
        environment_array.index("CANDIDATE_ENV_BIND_NOW")
    ) < environment_array.index("CANDIDATE_ENV_LSAN")
    environment_check = eager.split(
        "static int require_exact_candidate_environment", 1
    )[1].split("static int set_capability_mask", 1)[0]
    assert (
        "bytes + sizeof(CANDIDATE_ENV_GLIBC),\n"
        "                CANDIDATE_ENV_BIND_NOW"
    ) in environment_check
    assert (
        "bytes + sizeof(CANDIDATE_ENV_GLIBC)\n"
        "                    + sizeof(CANDIDATE_ENV_BIND_NOW),\n"
        "                CANDIDATE_ENV_LSAN"
    ) in environment_check
    assert eager_plan.live_object_policy.policy_sha256 in eager
    assert eager_plan.live_object_policy.expected_closure_sha256 in eager
    assert eager.count('#define PROTOCOL_VERSION "v4e1"') == 1
    assert eager.count('#define PROTOCOL_VERSION "v4c1"') == 0
    assert eager.count("struct runtime_environment_record") == 4
    assert eager.count("capture_app_exec_environment(") == 2
    assert eager.count('send_frame(wire, "APP_EXEC_ENV", payload)') == 1
    assert eager.count("POLICY_ENVIRONMENT_SHA256") == 2
    assert eager.count("POLICY_LOADER_SHA256") == 2
    app_exec = eager.split('phase = "app-exec";', 1)[1].split(
        "#if ORDERED_STARTUP_POLICY_ENABLED", 1
    )[0]
    assert app_exec.index("require_exact_candidate_environment(child)") < (
        app_exec.index("emit_app_exec_environment(")
    )
    assert "PTRACE_CONT" not in app_exec.split(
        "emit_app_exec_environment(", 1
    )[1]


def test_eager_ordered_renderer_binds_the_reminted_profile() -> None:
    plan = _phase1d5_eager_ordered_policy_plan()
    source = PROBE._render_held_parent_source(plan)

    assert source.count("#define ORDERED_STARTUP_POLICY_ENABLED 1") == 1
    assert source.count(plan.ordered_startup_policy.policy_sha256) == 1
    assert source.count(plan.live_object_policy.policy_sha256) == 1
    assert source.count('"LD_BIND_NOW=1"') == 1
    assert source.count('#define PROTOCOL_VERSION "v4e1"') == 1
    assert source.count('#define PROTOCOL_VERSION "v5c1"') == 1


def test_confined_eager_renderer_is_additive_and_preserves_prior_bytes() -> None:
    historical = PROBE._render_held_parent_source(_phase1d5_policy_plan())
    eager = PROBE._render_held_parent_source(
        _phase1d5_eager_ordered_policy_plan()
    )
    plan = _phase1d5_confined_eager_ordered_policy_plan()
    confined = PROBE._render_held_parent_source(plan)

    assert hashlib.sha256(historical.encode("utf-8")).hexdigest() == (
        "6ab7b9e4bcb8f162c1accd64e95eb3c46b9ac639116e6d38a4407bf7fd681d8b"
    )
    assert hashlib.sha256(eager.encode("utf-8")).hexdigest() == (
        "42ac949bdb90bf8472eddf3db8da100df4766190999225bc30e1dc4b0dc0e565"
    )
    assert hashlib.sha256(confined.encode("utf-8")).hexdigest() == (
        "433dbde571e8b8dde70dfa66fd36def23795fd92dedf9c4b3b74e57870e38b28"
    )
    assert len(confined) == len(eager)
    assert confined != eager
    assert confined != historical
    assert confined.count('"LD_BIND_NOW=1"') == 1
    assert confined.count(plan.live_object_policy.policy_sha256) == 1
    assert confined.count(plan.ordered_startup_policy.policy_sha256) == 1


def test_confined_eager_renderer_rejects_eager_policy_cross_splice() -> None:
    plan = _phase1d5_confined_eager_ordered_policy_plan()
    plan.ordered_startup_policy = (
        _phase1d5_eager_ordered_policy_plan().ordered_startup_policy
    )

    with pytest.raises(ValueError, match="held object plan"):
        PROBE._render_held_parent_source(plan)


def test_eager_renderer_rejects_historical_ordered_profile_cross_splice() -> None:
    from strict_c_pipeline.src.verification.forward_edge_ordered_startup import (
        make_phase1d5_safe_fixture_ordered_startup_policy,
    )

    plan = _phase1d5_eager_ordered_policy_plan()
    plan.ordered_startup_policy = (
        make_phase1d5_safe_fixture_ordered_startup_policy()
    )

    with pytest.raises(ValueError, match="held object plan"):
        PROBE._render_held_parent_source(plan)


@pytest.mark.parametrize(
    ("environment", "bind_now"),
    (
        (
            (
                ("GLIBC_TUNABLES", "glibc.cpu.hwcaps=SHSTK"),
                ("LSAN_OPTIONS", "detect_leaks=0"),
            ),
            True,
        ),
        (
            (
                ("LSAN_OPTIONS", "detect_leaks=0"),
                ("LD_BIND_NOW", "1"),
                ("GLIBC_TUNABLES", "glibc.cpu.hwcaps=SHSTK"),
            ),
            True,
        ),
        (
            (
                ("AMBIENT", "1"),
                ("GLIBC_TUNABLES", "glibc.cpu.hwcaps=SHSTK"),
                ("LD_BIND_NOW", "1"),
                ("LSAN_OPTIONS", "detect_leaks=0"),
            ),
            True,
        ),
        (
            (
                ("GLIBC_TUNABLES", "changed"),
                ("LD_BIND_NOW", "1"),
                ("LSAN_OPTIONS", "detect_leaks=0"),
            ),
            True,
        ),
        (
            (
                ("GLIBC_TUNABLES", "glibc.cpu.hwcaps=SHSTK"),
                ("LD_BIND_NOW", "0"),
                ("LSAN_OPTIONS", "detect_leaks=0"),
            ),
            True,
        ),
        (
            (
                ("GLIBC_TUNABLES", "glibc.cpu.hwcaps=SHSTK"),
                ("LD_BIND_NOW", "1"),
                ("LSAN_OPTIONS", "detect_leaks=0"),
            ),
            False,
        ),
    ),
)
def test_eager_renderer_rejects_nested_environment_cross_splices(
    environment: tuple[tuple[str, str], ...],
    bind_now: bool,
) -> None:
    policy = _phase1d5_eager_policy_plan().live_object_policy
    object.__setattr__(policy.loader_policy, "environment", environment)
    object.__setattr__(policy.loader_policy, "bind_now", bind_now)

    with pytest.raises(ValueError, match="forged or stale"):
        PROBE._render_candidate_environment(PROBE.HELD_PARENT_SOURCE, policy)


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc unavailable")
def test_rendered_eager_parent_is_strict_c_warning_clean() -> None:
    source = PROBE._render_held_parent_source(_phase1d5_eager_policy_plan())
    result = subprocess.run(
        [
            "gcc", "-x", "c", "-std=c11", "-Wall", "-Wextra",
            "-Werror", "-pedantic", "-O2", "-fno-omit-frame-pointer",
            "-fsyntax-only", "-",
        ],
        input=source,
        text=True,
        capture_output=True,
        check=False,
        timeout=10.0,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert result.stderr == ""


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc unavailable")
def test_rendered_eager_ordered_parent_is_strict_c_warning_clean() -> None:
    source = PROBE._render_held_parent_source(
        _phase1d5_eager_ordered_policy_plan()
    )
    result = subprocess.run(
        [
            "gcc", "-x", "c", "-std=c11", "-Wall", "-Wextra",
            "-Werror", "-pedantic", "-O2", "-fno-omit-frame-pointer",
            "-fsyntax-only", "-",
        ],
        input=source,
        text=True,
        capture_output=True,
        check=False,
        timeout=10.0,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert result.stderr == ""


def test_rendered_phase1d5_parent_pins_ordered_startup_anchors() -> None:
    plan = _phase1d5_policy_plan()
    policy = plan.ordered_startup_policy
    source = PROBE._render_held_parent_source(plan)

    for token in (
        '#define ORDERED_STARTUP_POLICY_ENABLED 1',
        '#define PROTOCOL_VERSION "v5c1"',
        policy.root_path,
        policy.root_sha256,
        policy.root_block_sha256,
        policy.libc_path,
        policy.libc_sha256,
        policy.policy_sha256,
        f"UINT64_C({policy.root_entry_rip})",
        f"UINT64_C({policy.root_call_rip})",
        f"UINT64_C({policy.root_return_rip})",
        f"UINT64_C({policy.caller_rip})",
        "derive_ordered_libc_load_bias(",
        "require_ordered_root_block(child)",
        "install_dual_breakpoints(",
        "require_hardware_breakpoint_slot(child, 1UL)",
        'send_frame(&wire, "STARTUP_CALL"',
        'send_frame(&wire, "MAIN_ENTRY"',
    ):
        assert token in source

    root_entry = source.split('phase = "startup-root-entry";', 1)[1].split(
        'phase = "startup-root-call";', 1
    )[0]
    root_call = source.split('phase = "startup-root-call";', 1)[1].split(
        'phase = "startup-libc-call";', 1
    )[0]
    libc_call = source.split('phase = "startup-libc-call";', 1)[1].split(
        'phase = "startup-main-entry";', 1
    )[0]
    assert "STARTUP_ROOT_ENTRY_RIP" in root_entry
    assert "derive_ordered_libc_load_bias" in root_entry
    assert "STARTUP_ROOT_CALL_RIP" in root_call
    assert "startup_call_before" in root_call
    assert "startup_call_ssp != startup_entry_ssp" in root_call
    assert "PTRACE_SINGLEBLOCK" not in root_call
    assert "PTRACE_SINGLEBLOCK" in libc_call
    assert "startup_rsp_before - 8UL" in libc_call
    assert "startup_call_ssp - 8UL" in libc_call

    evidence = source.split('phase = "initial-evidence";', 1)[1].split(
        'phase = "command-loop";', 1
    )[0]
    assert evidence.index('send_frame(&wire, "STARTUP_CALL"') < (
        evidence.index('send_frame(&wire, "MAIN_ENTRY"')
    ) < evidence.index('send_frame(&wire, "OUTER_CALL"')


def test_phase1d5_dual_breakpoint_rejects_early_authentic_caller_edge() -> None:
    source = PROBE._render_held_parent_source(_phase1d5_policy_plan())
    helper = source.split("static int install_dual_breakpoints(", 1)[1].split(
        "static int require_hardware_breakpoint_slot(", 1
    )[0]
    main_wait = source.split('phase = "startup-main-entry";', 1)[1].split(
        'phase = "caller-breakpoint";', 1
    )[0]
    legacy_main_wait = main_wait.rsplit("#else", 1)[1].split("#endif", 1)[0]

    assert "write_debug_register(child, 0, first_rip)" in helper
    assert "write_debug_register(child, 1, second_rip)" in helper
    assert "write_debug_register(child, 7, 5UL)" in helper
    assert "STARTUP_CALLER_RIP" in main_wait
    assert "caller_call_rip" in main_wait
    assert legacy_main_wait.index("install_dual_breakpoints(") < legacy_main_wait.index(
        "PTRACE_CONT"
    ) < legacy_main_wait.index("wait_exact_trace_stop") < legacy_main_wait.index(
        "require_hardware_breakpoint_slot(child, 1UL)"
    )
    assert "require_hardware_breakpoint_slot(child, 2UL)" not in main_wait


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc unavailable")
def test_rendered_phase1d4_parent_is_strict_c_warning_clean() -> None:
    source = PROBE._render_held_parent_source(_phase1d4_policy_plan())
    result = subprocess.run(
        [
            "gcc", "-x", "c", "-std=c11", "-Wall", "-Wextra",
            "-Werror", "-pedantic", "-O2", "-fno-omit-frame-pointer",
            "-fsyntax-only", "-",
        ],
        input=source,
        text=True,
        capture_output=True,
        check=False,
        timeout=10.0,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert result.stderr == ""


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc unavailable")
def test_rendered_phase1d5_parent_is_strict_c_warning_clean() -> None:
    source = PROBE._render_held_parent_source(_phase1d5_policy_plan())
    result = subprocess.run(
        [
            "gcc", "-x", "c", "-std=c11", "-Wall", "-Wextra",
            "-Werror", "-pedantic", "-O2", "-fno-omit-frame-pointer",
            "-fsyntax-only", "-",
        ],
        input=source,
        text=True,
        capture_output=True,
        check=False,
        timeout=10.0,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert result.stderr == ""


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc unavailable")
def test_rendered_v5d1_parent_gates_startup_on_decoder_bind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    main_call_site = object()
    main_call_sha256 = "7" * 64
    policy = SimpleNamespace(
        policy_sha256="6" * 64,
        libc_main_call_site=main_call_site,
        decoder_spans=(
            SimpleNamespace(
                location=main_call_site,
                raw_sha256=main_call_sha256,
            ),
        ),
    )
    monkeypatch.setattr(
        PROBE,
        "_validated_live_decoder_policy",
        lambda _plan, value, _deadline=None: value,
    )
    source = PROBE._render_held_parent_source(
        _phase1d5_policy_plan(), policy
    )

    for token in (
        '#define LIVE_DECODER_POLICY_ENABLED 1',
        '#define PROTOCOL_VERSION "v5d1"',
        policy.policy_sha256,
        'send_frame(&wire, "BOOT_READY"',
        'send_frame(&wire, "ROOT_ENTRY"',
        'send_frame(&wire, "LIBC_MAIN_CALL"',
        '"d0"',
        '"d1"',
        'strcmp(fields[0], "BIND_DECODER")',
        'send_frame(wire, "DECODER_BOUND"',
        'strcmp(fields[0], "STARTUP_GO")',
        "reattest_held_object_evidence(",
        "close_held_object_maps(&object_evidence)",
        "PTRACE_SINGLEBLOCK",
        "LIVE_DECODER_LIBC_MAIN_CALL_SHA256",
        main_call_sha256,
    ):
        assert token in source
    binding = source.split(
        "static int run_decoder_binding_loop(", 1
    )[1].split("static int run_command_loop(", 1)[0]
    assert binding.index('strcmp(fields[0], "BIND_DECODER")') < (
        binding.index('strcmp(fields[0], "STARTUP_GO")')
    )


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc unavailable")
def test_rendered_v5d9a_dynamic_plt_lane_restores_exact_decoder_root(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    main_call_site = object()
    policy = SimpleNamespace(
        policy_sha256="6" * 64,
        libc_main_call_site=main_call_site,
        decoder_spans=(SimpleNamespace(
            location=main_call_site,
            raw_sha256="7" * 64,
        ),),
        complete_decoder_graph=False,
    )
    monkeypatch.setattr(
        PROBE,
        "_validated_live_decoder_policy",
        lambda _plan, value, _deadline=None: value,
    )
    historical = PROBE._render_held_parent_source(
        _phase1d5_policy_plan(), policy
    )
    source = PROBE._render_held_parent_source(
        _phase1d5_policy_plan(), policy, dynamic_plt_live_enabled=True
    )

    assert '#define PROTOCOL_VERSION "v5d1"' in historical
    assert "LIVE_DYNAMIC_PLT_LIVE_ENABLED" not in historical
    assert source.count("#define LIVE_DYNAMIC_PLT_LIVE_ENABLED 1") == 1
    assert source.count('#define PROTOCOL_VERSION "v5d9a"') == 1
    assert "LIVE_DYNAMIC_PLT_PROTECTION_ENABLED" not in source
    assert "ordinary_plt_protection_state" not in source
    for token in (
        "DYNAMIC_PLT_PREPARE",
        "DYNAMIC_PLT_PREPARED",
        "DYNAMIC_PLT_SINGLESTEP",
        "DYNAMIC_PLT_STOP",
        "DYNAMIC_PLT_FINISH",
        "DYNAMIC_PLT_FINISHED",
        "PTRACE_SINGLESTEP",
        "PTRACE_SETREGS",
        "wait_exact_trace_stop(",
        "require_single_root_task(child)",
        "dynamic_plt_jump_geometry(",
        "memcmp(\n                        &restored, &dynamic_plt_state.root",
    ):
        assert token in source
    assert source.index('strcmp(fields[0], "DYNAMIC_PLT_PREPARE")') < (
        source.index('strcmp(fields[0], "STARTUP_GO")')
    )

    result = subprocess.run(
        [
            "gcc", "-x", "c", "-std=c11", "-Wall", "-Wextra",
            "-Werror", "-pedantic", "-O2", "-fno-omit-frame-pointer",
            "-fsyntax-only", "-",
        ],
        input=source,
        text=True,
        capture_output=True,
        check=False,
        timeout=10.0,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert result.stderr == ""


def test_v5d9a_render_rejects_complete_graph_or_other_resume_lanes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    main_call_site = object()
    complete = SimpleNamespace(
        policy_sha256="6" * 64,
        libc_main_call_site=main_call_site,
        decoder_spans=(SimpleNamespace(
            location=main_call_site, raw_sha256="7" * 64,
        ),),
        complete_decoder_graph=True,
    )
    monkeypatch.setattr(
        PROBE,
        "_validated_live_decoder_policy",
        lambda _plan, value, _deadline=None: value,
    )

    with pytest.raises(ValueError, match="isolated graphless decoder lane"):
        PROBE._render_held_parent_source(
            _phase1d5_policy_plan(), complete,
            dynamic_plt_live_enabled=True,
        )


def test_rendered_v5d9b_interposition_lane_preserves_live_mechanics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    main_call_site = object()
    policy = SimpleNamespace(
        policy_sha256="6" * 64,
        libc_main_call_site=main_call_site,
        decoder_spans=(SimpleNamespace(
            location=main_call_site,
            raw_sha256="7" * 64,
        ),),
        complete_decoder_graph=False,
    )
    monkeypatch.setattr(
        PROBE,
        "_validated_live_decoder_policy",
        lambda _plan, value, _deadline=None: value,
    )

    source = PROBE._render_held_parent_source(
        _phase1d5_policy_plan(),
        policy,
        dynamic_plt_live_enabled=True,
        dynamic_plt_interposition_enabled=True,
    )

    assert source.count('#define PROTOCOL_VERSION "v5d9b"') == 1
    assert source.count("#define LIVE_DYNAMIC_PLT_LIVE_ENABLED 1") == 1
    assert "LIVE_DYNAMIC_PLT_PROTECTION_ENABLED" not in source
    assert "ordinary_plt_protection_state" not in source
    assert "DYNAMIC_PLT_SINGLESTEP" in source
    assert "PTRACE_SINGLESTEP" in source
    with pytest.raises(ValueError, match="requires dynamic PLT live"):
        PROBE._render_held_parent_source(
            _phase1d5_policy_plan(),
            policy,
            dynamic_plt_interposition_enabled=True,
        )


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc unavailable")
def test_rendered_v5d9c_protects_slots_then_installs_kill_all(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    main_call_site = object()
    policy = SimpleNamespace(
        policy_sha256="6" * 64,
        libc_main_call_site=main_call_site,
        decoder_spans=(SimpleNamespace(
            location=main_call_site,
            raw_sha256="7" * 64,
        ),),
        complete_decoder_graph=False,
    )
    monkeypatch.setattr(
        PROBE,
        "_validated_live_decoder_policy",
        lambda _plan, value, _deadline=None: value,
    )

    source = PROBE._render_held_parent_source(
        _phase1d5_policy_plan(),
        policy,
        dynamic_plt_live_enabled=True,
        dynamic_plt_interposition_enabled=True,
        dynamic_plt_protection_enabled=True,
    )

    assert source.count('#define PROTOCOL_VERSION "v5d9c"') == 1
    assert source.count("#define LIVE_DYNAMIC_PLT_PROTECTION_ENABLED 1") == 1
    for token in (
        "PLT_PROTECTION_BEGIN",
        "PLT_PROTECTION_SLOT",
        "PLT_PROTECTION_SPAN",
        "SYS_mprotect",
        "PROT_READ",
        "PTRACE_GETSIGINFO",
        "information.op != PTRACE_SYSCALL_INFO_NONE",
        "signal_information.si_code != TRAP_BRKPT",
        "*result = (int64_t)stopped.rax",
        "ordinary_plt_command_boundary(",
        "ordinary_plt_protection_state.completed = 1",
        "ordinary_plt_protection_state.completed_credentials = after",
        'child, start, end, "r--p"',
        "&dynamic_plt_state.root",
        "SYS_seccomp",
        "SECCOMP_FILTER_FLAG_TSYNC",
        "PLT_PROTECTION_FINISHED",
    ):
        assert token in source
    assert source.index('strcmp(fields[0], "PLT_PROTECTION_SPAN")') < (
        source.index('strcmp(fields[0], "PLT_PROTECTION_FINISH")')
    )
    result = subprocess.run(
        [
            "gcc", "-x", "c", "-std=c11", "-Wall", "-Wextra",
            "-Werror", "-pedantic", "-O2", "-fno-omit-frame-pointer",
            "-fsyntax-only", "-",
        ],
        input=source,
        text=True,
        capture_output=True,
        check=False,
        timeout=10.0,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert result.stderr == ""


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc unavailable")
def test_rendered_v5d9d_monitors_resolver_words_without_extra_mprotect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    main_call_site = object()
    policy = SimpleNamespace(
        policy_sha256="6" * 64,
        libc_main_call_site=main_call_site,
        decoder_spans=(SimpleNamespace(
            location=main_call_site,
            raw_sha256="7" * 64,
        ),),
        complete_decoder_graph=False,
    )
    monkeypatch.setattr(
        PROBE,
        "_validated_live_decoder_policy",
        lambda _plan, value, _deadline=None: value,
    )

    source = PROBE._render_held_parent_source(
        _phase1d5_policy_plan(),
        policy,
        dynamic_plt_live_enabled=True,
        dynamic_plt_interposition_enabled=True,
        dynamic_plt_protection_enabled=True,
        resolver_slot_monitor_enabled=True,
    )

    assert source.count('#define PROTOCOL_VERSION "v5d9d"') == 1
    assert source.count("#define LIVE_RESOLVER_SLOT_MONITOR_ENABLED 1") == 1
    for token in (
        "RESOLVER_MONITOR_BEGIN",
        "RESOLVER_MONITOR_SLOT",
        "RESOLVER_MONITOR_FINISH",
        "resolver_registered_count",
        'child, row->address, row->address + 8U,',
        '"r--p", &map_start, &map_end',
        "SYS_seccomp",
    ):
        assert token in source
    assert source.count("SYS_mprotect") == 1
    assert source.index('strcmp(fields[0], "RESOLVER_MONITOR_FINISH")') < (
        source.index('strcmp(fields[0], "PLT_PROTECTION_FINISH")')
    )
    result = subprocess.run(
        [
            "gcc", "-x", "c", "-std=c11", "-Wall", "-Wextra",
            "-Werror", "-pedantic", "-O2", "-fno-omit-frame-pointer",
            "-fsyntax-only", "-",
        ],
        input=source,
        text=True,
        capture_output=True,
        check=False,
        timeout=10.0,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert result.stderr == ""

    with pytest.raises(ValueError, match="requires interposition"):
        PROBE._render_held_parent_source(
            _phase1d5_policy_plan(),
            policy,
            dynamic_plt_live_enabled=True,
            dynamic_plt_protection_enabled=True,
        )


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc unavailable")
def test_rendered_v5d9e_captures_and_restores_pre_relocation_boundary(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    main_call_site = object()
    policy = SimpleNamespace(
        policy_sha256="6" * 64,
        libc_main_call_site=main_call_site,
        decoder_spans=(SimpleNamespace(
            location=main_call_site,
            raw_sha256="7" * 64,
        ),),
        complete_decoder_graph=False,
    )
    monkeypatch.setattr(
        PROBE,
        "_validated_live_decoder_policy",
        lambda _plan, value, _deadline=None: value,
    )
    boundary = object.__new__(
        pre_relocation.MissingRipPreRelocationBoundaryPlan
    )
    selectors = tuple(
        SimpleNamespace(
            site_object_index=3 if ordinal < 32 else 4,
            site_virtual_address=0x2000 + ordinal * 8,
            slot_virtual_address=0x8000 + ordinal * 8,
            resolver_object_index=3,
            resolver_virtual_address=(
                0x10000 + min(ordinal, 30) * 16
                if ordinal < 32
                else 0x30000 + ordinal * 16
            ),
            target_object_index=3 if ordinal < 32 else 0,
            target_virtual_address=0x50000 + ordinal * 16,
            method=(
                "observe_irelative_resolver_return_and_slot_write"
                if ordinal < 32
                else "bind_ifunc_interposition_selection_and_slot_write"
            ),
        )
        for ordinal in range(34)
    )
    causality_rows = tuple(
        SimpleNamespace(
            word=SimpleNamespace(selector=SimpleNamespace(
                resolver=SimpleNamespace(
                    object_index=selector.resolver_object_index,
                    virtual_address=selector.resolver_virtual_address,
                )
            )),
            method=selector.method,
            symbol_name=(None if ordinal < 32 else ("strlen", "memcpy")[ordinal - 32]),
            symbol_version=(
                None
                if ordinal < 32
                else ("GLIBC_2.2.5", "GLIBC_2.14")[ordinal - 32]
            ),
        )
        for ordinal, selector in enumerate(selectors)
    )
    for name, value in {
        "load_bias_anchors": tuple(
            SimpleNamespace(
                object_index=index,
                file_offset=0x1000,
                virtual_address=(0x401000 if index == 0 else 0x1000),
                span_size=0x2000,
            )
            for index in range(5)
        ),
        "selectors": selectors,
        "software_patch_count": 32,
        "object_count": 5,
        "slot_count": 34,
        "loader_object_index": 1,
        "loader_relocate_object_virtual_address": 0xF240,
        "loader_relocate_object_entry_bytes_hex": (
            "f30f1efa554889e54157415641554154"
        ),
        "plan_sha256": "8" * 64,
        "causality_plan_sha256": "9" * 64,
        "_source": SimpleNamespace(
            rows=causality_rows,
            irelative_count=32,
            interposition_count=2,
            unique_irelative_resolver_count=31,
            maximum_resolver_branch_steps=4096,
            _source=SimpleNamespace(
                _plan=SimpleNamespace(
                    _inventory=SimpleNamespace(
                        _plan=SimpleNamespace(
                            ordered_startup_policy=SimpleNamespace(
                                root_entry_rip=0x401000
                            )
                        )
                    )
                )
            )
        ),
    }.items():
        object.__setattr__(boundary, name, value)
    monkeypatch.setattr(
        pre_relocation.MissingRipPreRelocationBoundaryPlan,
        "canonical_bytes",
        lambda self: b"boundary-plan",
    )

    source = PROBE._render_held_parent_source(
        _phase1d5_policy_plan(),
        policy,
        dynamic_plt_live_enabled=True,
        dynamic_plt_interposition_enabled=True,
        dynamic_plt_protection_enabled=True,
        resolver_slot_monitor_enabled=True,
        pre_relocation_boundary_plan=boundary,
    )

    assert source.count('#define PROTOCOL_VERSION "v5d9e"') == 1
    for token in (
        "capture_pre_relocation_boundary",
        "install_software_breakpoint",
        "restore_software_breakpoint",
        "wait_software_breakpoint",
        "PRE_RELOC_BEGIN",
        "PRE_RELOC_BIAS",
        "PRE_RELOC_SLOT",
        "PRE_RELOC_PATCH",
        "PRE_RELOC_END",
    ):
        assert token in source
    assert '"%x\\t%x\\t%x"' in source
    assert '"%u\\t%u\\t%u"' not in source
    result = subprocess.run(
        [
            "gcc", "-x", "c", "-std=c11", "-Wall", "-Wextra",
            "-Werror", "-pedantic", "-O2", "-fno-omit-frame-pointer",
            "-fsyntax-only", "-",
        ],
        input=source,
        text=True,
        capture_output=True,
        check=False,
        timeout=10.0,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert result.stderr == ""

    causality_source = PROBE._render_held_parent_source(
        _phase1d5_policy_plan(),
        policy,
        dynamic_plt_live_enabled=True,
        dynamic_plt_interposition_enabled=True,
        dynamic_plt_protection_enabled=True,
        resolver_slot_monitor_enabled=True,
        pre_relocation_boundary_plan=boundary,
        resolver_causality_trace_enabled=True,
    )
    assert causality_source.count('#define PROTOCOL_VERSION "v5d9f"') == 1
    for token in (
        "capture_resolver_causality",
        "causality_configure_watchpoints",
        "causality_begin_resolver",
        "causality_trace_resolver_return",
        "CAUSALITY_BEGIN",
        "CAUSALITY_IREL",
        "CAUSALITY_IFUNC",
        "CAUSALITY_END",
    ):
        assert token in causality_source
    result = subprocess.run(
        [
            "gcc", "-x", "c", "-std=c11", "-Wall", "-Wextra",
            "-Werror", "-pedantic", "-O2", "-fno-omit-frame-pointer",
            "-fsyntax-only", "-",
        ],
        input=causality_source,
        text=True,
        capture_output=True,
        check=False,
        timeout=10.0,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert result.stderr == ""

    historical_causality_source = PROBE._render_held_parent_source(
        _phase1d5_policy_plan(),
        policy,
        dynamic_plt_live_enabled=True,
        dynamic_plt_interposition_enabled=True,
        dynamic_plt_protection_enabled=True,
        resolver_slot_monitor_enabled=True,
        pre_relocation_boundary_plan=boundary,
        resolver_causality_trace_enabled=True,
        nonzero_addend_slot_monitor_enabled=False,
    )
    assert historical_causality_source == causality_source

    nonzero_source = PROBE._render_held_parent_source(
        _phase1d5_policy_plan(),
        policy,
        dynamic_plt_live_enabled=True,
        dynamic_plt_interposition_enabled=True,
        dynamic_plt_protection_enabled=True,
        resolver_slot_monitor_enabled=True,
        pre_relocation_boundary_plan=boundary,
        resolver_causality_trace_enabled=True,
        nonzero_addend_slot_monitor_enabled=True,
    )
    assert nonzero_source.count('#define PROTOCOL_VERSION "v5d9g"') == 1
    for historical_version in ("v5d9d", "v5d9e", "v5d9f"):
        assert (
            nonzero_source.count(
                f'#define PROTOCOL_VERSION "{historical_version}"'
            )
            == 0
        )
    for token in (
        "#define LIVE_NONZERO_ADDEND_SLOT_MONITOR_ENABLED 1",
        "#define NONZERO_MONITOR_REQUIRED_SLOTS 8U",
        "NONZERO_MONITOR_BEGIN",
        "NONZERO_MONITOR_BEGUN",
        "NONZERO_MONITOR_SLOT",
        "NONZERO_MONITOR_SLOT_OK",
        "NONZERO_MONITOR_FINISH",
        "NONZERO_MONITOR_FINISHED",
        "NONZERO_MONITOR_POST_FILTERED",
        "validate_nonzero_addend_slots",
        'strcmp(fields[11], "r--p")',
        "peek_word(child",
        '"r--p", &map_start, &map_end',
    ):
        assert token in nonzero_source
    assert nonzero_source.count("SYS_mprotect") == 1
    assert nonzero_source.index('"NONZERO_MONITOR_POST_FILTERED"') < (
        nonzero_source.index('"PLT_PROTECTION_FINISHED"')
    )
    assert nonzero_source.count(
        "child, &nonzero_addend_slot_monitor_state"
    ) >= 4
    assert "LIVE_GLOB_DAT_TERMINAL_SLOT_MONITOR_ENABLED" not in nonzero_source
    assert "GLOB_DAT_TERMINAL_MONITOR_BEGIN" not in nonzero_source
    result = subprocess.run(
        [
            "gcc", "-x", "c", "-std=c11", "-Wall", "-Wextra",
            "-Werror", "-pedantic", "-O2", "-fno-omit-frame-pointer",
            "-fsyntax-only", "-",
        ],
        input=nonzero_source,
        text=True,
        capture_output=True,
        check=False,
        timeout=10.0,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert result.stderr == ""

    glob_dat_source = PROBE._render_held_parent_source(
        _phase1d5_policy_plan(),
        policy,
        dynamic_plt_live_enabled=True,
        dynamic_plt_interposition_enabled=True,
        dynamic_plt_protection_enabled=True,
        resolver_slot_monitor_enabled=True,
        pre_relocation_boundary_plan=boundary,
        resolver_causality_trace_enabled=True,
        glob_dat_terminal_slot_monitor_enabled=True,
    )
    assert glob_dat_source.count('#define PROTOCOL_VERSION "v5d9h"') == 1
    for historical_version in ("v5d9f", "v5d9g"):
        assert (
            glob_dat_source.count(
                f'#define PROTOCOL_VERSION "{historical_version}"'
            )
            == 0
        )
    for token in (
        "#define LIVE_GLOB_DAT_TERMINAL_SLOT_MONITOR_ENABLED 1",
        "#define GLOB_DAT_TERMINAL_REQUIRED_SLOTS 4U",
        "GLOB_DAT_TERMINAL_MONITOR_BEGIN",
        "GLOB_DAT_TERMINAL_MONITOR_BEGUN",
        "GLOB_DAT_TERMINAL_MONITOR_SLOT",
        "GLOB_DAT_TERMINAL_MONITOR_SLOT_OK",
        "GLOB_DAT_TERMINAL_MONITOR_FINISH",
        "GLOB_DAT_TERMINAL_MONITOR_FINISHED",
        "GLOB_DAT_TERMINAL_MONITOR_POST_FILTERED",
        "validate_glob_dat_terminal_slots",
        "glob_dat_terminal_monitor=pre_span_slot_failed",
        "row->value != 0U",
        "map_start > row->map_start",
        "map_end < row->map_end",
        "value != 0U",
        "parse_hex_u64(fields[10], 0, &value)",
        "field_count != 14U",
        'strcmp(fields[13], "r--p")',
        "parse_hex_u64(fields[11], 1, &map_start)",
        "parse_hex_u64(fields[12], 1, &map_end)",
        "fields[13],\n                        &current_map_start, &current_map_end",
        "current_map_start > map_start",
        "current_map_end < map_end",
        '"%s\\t%s\\t%s\\t%llx\\t%llx\\t%llx\\t%llx\\t%llx"',
    ):
        assert token in glob_dat_source
    assert "LIVE_NONZERO_ADDEND_SLOT_MONITOR_ENABLED" not in glob_dat_source
    assert "NONZERO_MONITOR_BEGIN" not in glob_dat_source
    assert "map_start != row->map_start" not in glob_dat_source
    assert "map_end != row->map_end" not in glob_dat_source
    assert glob_dat_source.count("SYS_mprotect") == 1
    assert glob_dat_source.index(
        '"GLOB_DAT_TERMINAL_MONITOR_POST_FILTERED"'
    ) < glob_dat_source.index('"PLT_PROTECTION_FINISHED"')
    assert glob_dat_source.count(
        "child, &glob_dat_terminal_slot_monitor_state"
    ) >= 4
    assert glob_dat_source.index(
        "glob_dat_terminal_monitor=pre_span_slot_failed"
    ) < glob_dat_source.index("SYS_mprotect, start")
    result = subprocess.run(
        [
            "gcc", "-x", "c", "-std=c11", "-Wall", "-Wextra",
            "-Werror", "-pedantic", "-O2", "-fno-omit-frame-pointer",
            "-fsyntax-only", "-",
        ],
        input=glob_dat_source,
        text=True,
        capture_output=True,
        check=False,
        timeout=10.0,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert result.stderr == ""

    startup_source = PROBE._render_held_parent_source(
        _phase1d5_policy_plan(),
        policy,
        dynamic_plt_live_enabled=True,
        dynamic_plt_interposition_enabled=True,
        dynamic_plt_protection_enabled=True,
        resolver_slot_monitor_enabled=True,
        pre_relocation_boundary_plan=boundary,
        resolver_causality_trace_enabled=True,
        startup_singleton_slot_monitor_enabled=True,
    )
    assert startup_source.count('#define PROTOCOL_VERSION "v5d9i"') == 1
    for historical_version in ("v5d9g", "v5d9h"):
        assert (
            startup_source.count(
                f'#define PROTOCOL_VERSION "{historical_version}"'
            )
            == 0
        )
    for token in (
        "#define LIVE_STARTUP_SINGLETON_SLOT_MONITOR_ENABLED 1",
        "#define STARTUP_SINGLETON_REQUIRED_SLOTS 1U",
        "STARTUP_SINGLETON_MONITOR_BEGIN",
        "STARTUP_SINGLETON_MONITOR_BEGUN",
        "STARTUP_SINGLETON_MONITOR_SLOT",
        "STARTUP_SINGLETON_MONITOR_SLOT_OK",
        "STARTUP_SINGLETON_MONITOR_FINISH",
        "STARTUP_SINGLETON_MONITOR_FINISHED",
        "STARTUP_SINGLETON_MONITOR_POST_FILTERED",
        "validate_startup_singleton_slots",
        "row->value == 0U",
        "value == 0U",
        "map_start > row->map_start",
        "map_end < row->map_end",
    ):
        assert token in startup_source
    assert "LIVE_GLOB_DAT_TERMINAL_SLOT_MONITOR_ENABLED" not in startup_source
    assert "GLOB_DAT_TERMINAL_MONITOR_BEGIN" not in startup_source
    assert "LIVE_NONZERO_ADDEND_SLOT_MONITOR_ENABLED" not in startup_source
    assert startup_source.index(
        '"STARTUP_SINGLETON_MONITOR_POST_FILTERED"'
    ) < startup_source.index('"PLT_PROTECTION_FINISHED"')
    assert startup_source.count(
        "child, &startup_singleton_slot_monitor_state"
    ) >= 4
    result = subprocess.run(
        [
            "gcc", "-x", "c", "-std=c11", "-Wall", "-Wextra",
            "-Werror", "-pedantic", "-O2", "-fno-omit-frame-pointer",
            "-fsyntax-only", "-",
        ],
        input=startup_source,
        text=True,
        capture_output=True,
        check=False,
        timeout=10.0,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert result.stderr == ""

    assert {
        version: hashlib.sha256(source.encode("utf-8")).hexdigest()
        for version, source in (
            ("v5d9f", causality_source),
            ("v5d9g", nonzero_source),
            ("v5d9h", glob_dat_source),
            ("v5d9i", startup_source),
        )
    } == {
        "v5d9f": (
            "ea748b14770a6948dd80a2efbd301576398d53f176199f2ddc7ed05c346f4eaa"
        ),
        "v5d9g": (
            "e53d4548dff526f6c2bfc23037ead1ecbe2d8f3a50442bb7be3b71f061ab9062"
        ),
        "v5d9h": (
            "07a2943c93e9ebbe87d9e113358075161a2caf095047bfbe7383c6949489ff11"
        ),
        "v5d9i": (
            "7ea274f83c2c371783a10adfb7375adc4d8af078ba2e249ad45cc35272f86989"
        ),
    }

    lazy_source = PROBE._render_held_parent_source(
        _phase1d5_policy_plan(),
        policy,
        dynamic_plt_live_enabled=True,
        dynamic_plt_interposition_enabled=True,
        dynamic_plt_protection_enabled=True,
        resolver_slot_monitor_enabled=True,
        pre_relocation_boundary_plan=boundary,
        resolver_causality_trace_enabled=True,
        startup_singleton_slot_monitor_enabled=True,
        lazy_jump_slot_monitor_enabled=True,
    )
    assert lazy_source.count('#define PROTOCOL_VERSION "v5d9j"') == 1
    assert '#define PROTOCOL_VERSION "v5d9i"' not in lazy_source
    for token in (
        "#define LIVE_STARTUP_SINGLETON_SLOT_MONITOR_ENABLED 1",
        "#define LIVE_LAZY_JUMP_SLOT_MONITOR_ENABLED 1",
        "#define LAZY_JUMP_SLOT_MONITOR_REQUIRED_SLOTS 10U",
        "LAZY_JUMP_SLOT_MONITOR_BEGIN",
        "LAZY_JUMP_SLOT_MONITOR_SLOT",
        "LAZY_JUMP_SLOT_MONITOR_FINISH",
        "LAZY_JUMP_SLOT_MONITOR_POST_FILTERED",
        "validate_active_lazy_jump_slots",
        "protect_lazy_jump_slots_for_span",
    ):
        assert token in lazy_source
    assert lazy_source.count("value < 100ULL || value > 600000ULL") == 1
    assert "value < 100ULL || value > 2400000ULL" not in lazy_source
    assert lazy_source.count("SYS_mprotect") == 1
    assert lazy_source.index('"LAZY_JUMP_SLOT_MONITOR_FINISHED"') < (
        lazy_source.index('"PLT_PROTECTION_FINISH"')
    )
    assert lazy_source.index(
        '"LAZY_JUMP_SLOT_MONITOR_POST_FILTERED"'
    ) < lazy_source.index('"STARTUP_SINGLETON_MONITOR_POST_FILTERED"')
    result = subprocess.run(
        [
            "gcc", "-x", "c", "-std=c11", "-Wall", "-Wextra",
            "-Werror", "-pedantic", "-O2", "-fno-omit-frame-pointer",
            "-fsyntax-only", "-",
        ],
        input=lazy_source,
        text=True,
        capture_output=True,
        check=False,
        timeout=10.0,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert result.stderr == ""

    loader_source = PROBE._render_held_parent_source(
        _phase1d5_policy_plan(),
        policy,
        dynamic_plt_live_enabled=True,
        dynamic_plt_interposition_enabled=True,
        dynamic_plt_protection_enabled=True,
        resolver_slot_monitor_enabled=True,
        pre_relocation_boundary_plan=boundary,
        resolver_causality_trace_enabled=True,
        startup_singleton_slot_monitor_enabled=True,
        lazy_jump_slot_monitor_enabled=True,
        loader_relro_hook_monitor_enabled=True,
    )
    assert loader_source.count('#define PROTOCOL_VERSION "v5d9k"') == 1
    assert '#define PROTOCOL_VERSION "v5d9j"' not in loader_source
    assert (
        loader_source.count(
            "#define STARTUP_SINGLETON_REQUIRED_SLOTS 6U"
        )
        == 1
    )
    assert "row->value == 0U" in loader_source
    assert "ordinary_plt_slot_word(" in loader_source
    assert loader_source.index(
        '"STARTUP_SINGLETON_MONITOR_FINISHED"'
    ) < loader_source.index('"PLT_PROTECTION_FINISH"')
    assert loader_source.index(
        '"PLT_PROTECTION_FINISH"'
    ) < loader_source.index(
        '"STARTUP_SINGLETON_MONITOR_POST_FILTERED"'
    )
    result = subprocess.run(
        [
            "gcc", "-x", "c", "-std=c11", "-Wall", "-Wextra",
            "-Werror", "-pedantic", "-O2", "-fno-omit-frame-pointer",
            "-fsyntax-only", "-",
        ],
        input=loader_source,
        text=True,
        capture_output=True,
        check=False,
        timeout=10.0,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert result.stderr == ""

    terminal_zero_source = PROBE._render_held_parent_source(
        _phase1d5_policy_plan(),
        policy,
        dynamic_plt_live_enabled=True,
        dynamic_plt_interposition_enabled=True,
        dynamic_plt_protection_enabled=True,
        resolver_slot_monitor_enabled=True,
        pre_relocation_boundary_plan=boundary,
        resolver_causality_trace_enabled=True,
        startup_singleton_slot_monitor_enabled=True,
        lazy_jump_slot_monitor_enabled=True,
        loader_relro_hook_monitor_enabled=True,
        terminal_zero_callback_monitor_enabled=True,
    )
    assert terminal_zero_source.count(
        '#define PROTOCOL_VERSION "v5d9l"'
    ) == 1
    assert (
        "#define STARTUP_SINGLETON_REQUIRED_SLOTS 9U"
        in terminal_zero_source
    )
    assert "index < 6U && row->value == 0U" in terminal_zero_source
    assert "index >= 6U && row->value != 0U" in terminal_zero_source
    assert "ordinal < 6U && value == 0U" in terminal_zero_source
    assert "ordinal >= 6U && value != 0U" in terminal_zero_source
    assert '(index < 6U ? "r--p" : "rw-p")' in terminal_zero_source
    assert (
        'ordinal < 6U && strcmp(fields[13], "r--p") != 0'
        in terminal_zero_source
    )
    assert (
        'ordinal >= 6U && strcmp(fields[13], "rw-p") != 0'
        in terminal_zero_source
    )
    result = subprocess.run(
        [
            "gcc", "-x", "c", "-std=c11", "-Wall", "-Wextra",
            "-Werror", "-pedantic", "-O2", "-fno-omit-frame-pointer",
            "-fsyntax-only", "-",
        ],
        input=terminal_zero_source,
        text=True,
        capture_output=True,
        check=False,
        timeout=10.0,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert result.stderr == ""

    asan_monitor = object.__new__(
        asan_writer_plan.AsanInterceptorWriterMonitorPlan
    )
    for name, value in {
        "registrations": tuple(
            SimpleNamespace(
                runtime_slot_address=0xA80000 + ordinal * 8,
                writer_return_runtime_address=0x430000 + ordinal * 16,
            )
            for ordinal in range(11)
        ),
        "registration_count": 11,
        "slot_count": 11,
        "writer_entry_calls": tuple(
            SimpleNamespace(
                runtime_slot_address=0xA80000 + ordinal * 8,
                writer_return_runtime_address=0x430000 + ordinal * 16,
                target_ordinal=ordinal,
                dynamic_slot=False,
            )
            for ordinal in range(11)
        ),
        "writer_entry_call_count": 11,
        "writer_entry_runtime_address": 0x4F9940,
        "writer_post_store_rips": (0x4F997A, 0x4F99A6),
        "plan_sha256": "a" * 64,
        "application_sha256": _phase1d5_policy_plan().elf_sha256,
    }.items():
        object.__setattr__(asan_monitor, name, value)
    monkeypatch.setattr(
        asan_writer_plan.AsanInterceptorWriterMonitorPlan,
        "canonical_bytes",
        lambda self: b"asan-writer-monitor-plan",
    )
    asan_source = PROBE._render_held_parent_source(
        _phase1d5_policy_plan(),
        policy,
        dynamic_plt_live_enabled=True,
        dynamic_plt_interposition_enabled=True,
        dynamic_plt_protection_enabled=True,
        resolver_slot_monitor_enabled=True,
        pre_relocation_boundary_plan=boundary,
        resolver_causality_trace_enabled=True,
        startup_singleton_slot_monitor_enabled=True,
        lazy_jump_slot_monitor_enabled=True,
        loader_relro_hook_monitor_enabled=True,
        terminal_zero_callback_monitor_enabled=True,
        asan_writer_monitor_plan=asan_monitor,
        asan_write_protocol_loop_enabled=True,
    )
    assert asan_source.count('#define PROTOCOL_VERSION "v5d9r"') == 1
    assert "#define LIVE_ASAN_WRITER_MONITOR_ENABLED 1" in asan_source
    assert "#define LIVE_ASAN_WRITE_PROTOCOL_ENABLED 1" in asan_source
    assert "#define LIVE_ASAN_WRITE_PROTOCOL_LOOP_ENABLED 1" in asan_source
    assert asan_source.count("value < 100ULL || value > 10800000ULL") == 1
    assert "value < 100ULL || value > 2400000ULL" not in asan_source
    assert "value < 100ULL || value > 600000ULL" not in asan_source
    assert "value < 100ULL || value > 60000ULL" not in asan_source
    assert asan_source.count('"WRITE_BLOCK_STOP"') == 1
    assert asan_source.count('"WRITE_BLOCK_RESPONSE"') == 1
    response_check = asan_source.index(
        'strcmp(fields[0], "WRITE_BLOCK_RESPONSE")'
    )
    read_check = asan_source.index(
        'strcmp(fields[0], "READ") == 0'
    )
    read_reply = asan_source.index(
        "send_tracee_memory(\n                    wire, child, parent_filters,"
    )
    mode_check = asan_source.index(
        'strcmp(fields[5], "single_step")'
    )
    resume_choice = asan_source.index(
        'request = strcmp(fields[5], "single_step")'
    )
    ptrace_resume = asan_source.index("if (ptrace(request, child")
    assert read_check < read_reply < response_check
    assert response_check < mode_check < resume_choice < ptrace_resume
    assert "require_credential_boundary(child, parent_filters)" in asan_source
    assert "require_single_root_task(child)" in asan_source
    assert "asan_write_protocol=read_failed" in asan_source
    assert "wire, child, parent_filters, &write_protocol" in asan_source
    assert "response_start != stopped_rip" in asan_source
    assert "response_end <= response_start" in asan_source
    assert "asan_write_protocol_valid_hex_frame(fields[11])" in asan_source
    assert "asan_write_protocol_object_index(" in asan_source
    assert "asan_write_protocol_resume(" in asan_source
    assert asan_source.count(
        "#define ASAN_WRITE_PROTOCOL_TERMINAL_DRAIN_NS "
        "UINT64_C(5000000000)"
    ) == 1
    assert asan_source.count(
        "asan_write_protocol_trace_deadline(&wire)"
    ) == 1
    trace_deadline = asan_source[
        asan_source.index(
            "static uint64_t asan_write_protocol_trace_deadline("
        ):
        asan_source.index("\nstruct asan_write_protocol_state")
    ]
    assert "wire->deadline_ns - ASAN_WRITE_PROTOCOL_TERMINAL_DRAIN_NS" in (
        trace_deadline
    )
    assert "<= ASAN_WRITE_PROTOCOL_TERMINAL_DRAIN_NS" in trace_deadline
    causality_call = asan_source[
        asan_source.index("if (capture_resolver_causality("):
        asan_source.index(
            "#if ORDERED_STARTUP_POLICY_ENABLED",
            asan_source.index("if (capture_resolver_causality("),
        )
    ]
    assert "wire.deadline_ns" not in causality_call
    assert "asan_write_protocol_trace_deadline(&wire)" in causality_call
    assert "wait_exact_asan_write_stop(" in asan_source
    assert "asan_write_exact_stop=mismatch expected=%ld observed=%ld" in asan_source
    assert "asan_write_exact_stop=event_mismatch pid=%ld status=%x" in asan_source
    assert "asan_write_exact_stop=siginfo_failed pid=%ld status=%x" in asan_source
    assert "asan_write_exact_stop=code_mismatch pid=%ld status=%x" in asan_source
    assert "code == TRAP_TRACE || code == TRAP_HWBKPT" in asan_source
    assert "code == TRAP_BRKPT || code == SI_KERNEL" in asan_source
    assert "wait_exact_asan_write_stop(\n            child, request" in asan_source
    assert "trap_code == TRAP_TRACE" in asan_source
    assert "debug_status & (1UL << 14U)" in asan_source
    assert "trap_code != TRAP_HWBKPT && !combined_step_watch" in asan_source
    exact_wait = asan_source[
        asan_source.index("static int wait_exact_trace_stop("):
        asan_source.index("static int wait_exact_seccomp_stop(")
    ]
    assert "waitpid(-1, &status, __WALL | WNOHANG)" in exact_wait
    assert "exact_trace_stop=mismatch expected=%ld observed=%ld" in exact_wait
    assert '" status=%x stopped=%d signal=%d event=%x errno=%d\\n"' in exact_wait
    assert "exact_trace_stop=event_mismatch pid=%ld status=%x" in exact_wait
    assert "exact_trace_stop=siginfo_failed pid=%ld status=%x" in exact_wait
    assert "exact_trace_stop=hardware_code_mismatch pid=%ld" in exact_wait
    assert "exact_trace_stop=trace_code_mismatch pid=%ld" in exact_wait
    causality_capture = asan_source[
        asan_source.index("static int capture_resolver_causality("):
        asan_source.index("static int emit_resolver_causality(")
    ]
    assert causality_capture.count("asan_write_protocol_resume(") == 1
    assert "asan_write_protocol=ordinary_continue_failed" not in causality_capture
    assert "asan_write_protocol=ordinary_wait_failed" not in causality_capture
    assert "load_bias >= stopped_rip" in asan_source
    assert (
        "(uint64_t)boundary->load_biases[write_object_index]"
        in asan_source
    )
    assert "information.si_code == TRAP_TRACE" in asan_source
    assert "write_protocol.block_completion_stop" in asan_source
    assert "state->block_completion_stop = 1" in asan_source
    assert "request == PTRACE_SINGLEBLOCK" in asan_source
    assert 'strcmp(fields[5], "counted_loop") == 0' in asan_source
    assert "? PTRACE_CONT : PTRACE_SINGLEBLOCK" in asan_source
    assert "asan_write_protocol=counted_install_failed" in asan_source
    assert "asan_write_protocol=counted_wait_failed" in asan_source
    assert "asan_write_protocol=counted_setregs_failed" in asan_source
    assert "install_software_breakpoint(" in asan_source
    assert "wait_software_breakpoint(" in asan_source
    assert "restore_software_breakpoint(" in asan_source
    block_completion = asan_source[
        asan_source.index("if (request == PTRACE_SINGLEBLOCK"):
        asan_source.index("state->block_completion_stop = 1")
    ]
    assert "after->rip == response_end" not in block_completion
    assert "taken control transfer stops at its target" in asan_source
    assert "(*debug_status & 0xfUL) == 0UL" in asan_source
    assert "(*debug_status & (1UL << 14U)) != 0UL" in asan_source
    assert (
        "information->si_code == TRAP_BRKPT\n"
        "            && (state->resume_count & UINT64_C(1023)) == 0U"
    ) in asan_source
    assert 'dr6=%lx errno=%d\\n"' in asan_source
    assert 'rip=%llx active=%s\\n"' in asan_source
    for diagnostic in (
        "asan_write_protocol=exchange_failed",
        "asan_write_protocol=resume_failed",
        "asan_write_protocol=wait_failed",
        "asan_write_protocol=stop_read_failed",
        "asan_write_protocol=brkpt_stop",
        "asan_write_protocol=resume_count_overflow",
        "asan_write_protocol=progress",
        "asan_write_protocol=pre_resume_getregs_failed",
        "asan_write_protocol=pre_resume_object_failed",
    ):
        assert diagnostic in asan_source
    object_helper = asan_source[
        asan_source.index("static int asan_write_protocol_object_index("):
        asan_source.index("\nint asan_write_protocol_resume(")
    ]
    assert "boundary->load_biases[index]" in object_helper
    assert "PRE_RELOCATION_LOAD_BIAS_ANCHORS[index]" in object_helper
    assert "runtime_start = bias + virtual_address" in object_helper
    assert "stopped_rip - runtime_start >= span_size" in object_helper
    assert "POLICY_OBJECTS[index].size" not in object_helper
    assert "collect_maps(" not in object_helper
    assert "/proc/" not in object_helper
    object_helper_program = f"""
#include <stddef.h>
#include <stdint.h>

#define PRE_RELOCATION_OBJECT_COUNT 2U

struct pre_relocation_load_bias_anchor {{
    size_t object_index;
    unsigned long long file_offset;
    unsigned long virtual_address;
    unsigned long span_size;
}};

struct pre_relocation_boundary_state {{
    unsigned long load_biases[PRE_RELOCATION_OBJECT_COUNT];
    int captured;
}};

static const struct pre_relocation_load_bias_anchor
PRE_RELOCATION_LOAD_BIAS_ANCHORS[PRE_RELOCATION_OBJECT_COUNT] = {{
    {{0U, UINT64_C(0), UINT64_C(0x401000), UINT64_C(0x100000)}},
    {{1U, UINT64_C(0), UINT64_C(0x1000), UINT64_C(0x2000)}},
}};

{object_helper}

int main(void) {{
    struct pre_relocation_boundary_state boundary = {{
        {{0UL, 0x7f0000000000UL}}, 1
    }};
    size_t object_index = 99U;
    if (asan_write_protocol_object_index(
            &boundary, UINT64_C(0x4f9940), &object_index) != 0
            || object_index != 0U) {{
        return 1;
    }}
    if (asan_write_protocol_object_index(
            &boundary, UINT64_C(0x401000), &object_index) != 0
            || object_index != 0U) {{
        return 2;
    }}
    if (asan_write_protocol_object_index(
            &boundary, UINT64_C(0x501000), &object_index) == 0) {{
        return 3;
    }}
    if (asan_write_protocol_object_index(
            &boundary, UINT64_C(0x7f0000001800), &object_index) != 0
            || object_index != 1U) {{
        return 4;
    }}
    if (asan_write_protocol_object_index(
            &boundary, UINT64_C(0x400fff), &object_index) == 0) {{
        return 5;
    }}
    return 0;
}}
"""
    object_helper_binary = tmp_path / "asan-write-object-helper"
    object_helper_compile = subprocess.run(
        [
            "gcc", "-x", "c", "-std=c11", "-Wall", "-Wextra",
            "-Werror", "-pedantic", "-O2", "-o",
            str(object_helper_binary), "-",
        ],
        input=object_helper_program,
        text=True,
        capture_output=True,
        check=False,
        timeout=10.0,
    )
    assert object_helper_compile.returncode == 0, object_helper_compile.stderr
    object_helper_run = subprocess.run(
        [str(object_helper_binary)],
        text=True,
        capture_output=True,
        check=False,
        timeout=10.0,
    )
    assert object_helper_run.returncode == 0, object_helper_run.stderr
    assert asan_source.count("ASAN_WRITER_REGISTRATIONS") == 6
    for token in (
        "state->rows[index].entry_observed",
        "ASAN_WRITER_REGISTRATIONS[index].return_address",
        "index == ASAN_WRITER_SLOT_COUNT",
        "addresses[3] != 0UL",
        "*enabled_mask |= 8UL",
        "(debug_status & 0xfUL) != 8UL",
        "registers->r12 != spec->slot",
        "value != (unsigned long)registers->rax",
        "ASAN_WRITER_ENTRY_CALLS",
        "asan_writer_runtime_passthrough_return(",
        '"asan_writer_entry=call_missing_or_duplicate call=%zx"',
        '"asan_writer_entry=passthrough_install_or_collision_failed"',
        '"asan_writer=passthrough_return_failed call=%zx"',
        '"asan_writer_entry=state_mismatch patch=%d active=%zx"',
        '"asan_writer_entry=return_read_failed rsp=%llx errno=%d',
        '"asan_writer_entry=registration_mismatch index=%zx',
        '"asan_writer_entry=restore_failed index=%zx rsi=%llx',
        '"asan_writer_entry=setregs_failed index=%zx errno=%d',
        '"asan_writer=entry_failed active=%zx entries=%zx"',
        '"asan_writer=write_failed active=%zx entries=%zx"',
        "state->entry_count != ASAN_WRITER_SLOT_COUNT",
        "state->write_count != ASAN_WRITER_SLOT_COUNT",
        "asan_writer_runtime_finish(",
        '"ASAN_WRITER_BEGIN"',
        '"ASAN_WRITER_ROW"',
        '"ASAN_WRITER_END"',
        "emit_asan_writer_runtime(",
    ):
        assert token in asan_source
    result = subprocess.run(
        [
            "gcc", "-x", "c", "-std=c11", "-Wall", "-Wextra",
            "-Werror", "-pedantic", "-O2", "-fno-omit-frame-pointer",
            "-fsyntax-only", "-",
        ],
        input=asan_source,
        text=True,
        capture_output=True,
        check=False,
        timeout=10.0,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert result.stderr == ""
    with pytest.raises(
        ValueError,
        match="ASan writer monitor plan has the wrong exact type",
    ):
        PROBE._render_held_parent_source(
            _phase1d5_policy_plan(),
            policy,
            asan_writer_monitor_plan=object(),
        )
    with pytest.raises(
        ValueError,
        match="retained state lacks its plan",
    ):
        PROBE._render_held_parent_source(
            _phase1d5_policy_plan(),
            policy,
            asan_writer_monitor_plan_state=b"orphan",
        )
    with pytest.raises(
        ValueError,
        match="requires terminal-zero monitoring",
    ):
        PROBE._render_held_parent_source(
            _phase1d5_policy_plan(),
            policy,
            asan_writer_monitor_plan=asan_monitor,
        )

    with pytest.raises(
        ValueError,
        match="requires resolver causality tracing",
    ):
        PROBE._render_held_parent_source(
            _phase1d5_policy_plan(),
            policy,
            nonzero_addend_slot_monitor_enabled=True,
        )
    with pytest.raises(ValueError, match="enablement must be bool"):
        PROBE._render_held_parent_source(
            _phase1d5_policy_plan(),
            policy,
            nonzero_addend_slot_monitor_enabled=1,
        )
    with pytest.raises(
        ValueError,
        match="requires resolver causality tracing",
    ):
        PROBE._render_held_parent_source(
            _phase1d5_policy_plan(),
            policy,
            glob_dat_terminal_slot_monitor_enabled=True,
        )
    with pytest.raises(ValueError, match="enablement must be bool"):
        PROBE._render_held_parent_source(
            _phase1d5_policy_plan(),
            policy,
            glob_dat_terminal_slot_monitor_enabled=1,
        )
    with pytest.raises(ValueError, match="mutually exclusive"):
        PROBE._render_held_parent_source(
            _phase1d5_policy_plan(),
            policy,
            dynamic_plt_live_enabled=True,
            dynamic_plt_interposition_enabled=True,
            dynamic_plt_protection_enabled=True,
            resolver_slot_monitor_enabled=True,
            pre_relocation_boundary_plan=boundary,
            resolver_causality_trace_enabled=True,
            nonzero_addend_slot_monitor_enabled=True,
            glob_dat_terminal_slot_monitor_enabled=True,
        )
    with pytest.raises(ValueError, match="enablement must be bool"):
        PROBE._render_held_parent_source(
            _phase1d5_policy_plan(),
            policy,
            startup_singleton_slot_monitor_enabled=1,
        )
    with pytest.raises(ValueError, match="requires startup singleton"):
        PROBE._render_held_parent_source(
            _phase1d5_policy_plan(),
            policy,
            lazy_jump_slot_monitor_enabled=True,
        )
    with pytest.raises(ValueError, match="requires lazy JUMP_SLOT"):
        PROBE._render_held_parent_source(
            _phase1d5_policy_plan(),
            policy,
            loader_relro_hook_monitor_enabled=True,
        )
    with pytest.raises(
        ValueError,
        match="requires loader RELRO",
    ):
        PROBE._render_held_parent_source(
            _phase1d5_policy_plan(),
            policy,
            terminal_zero_callback_monitor_enabled=True,
        )
    with pytest.raises(ValueError, match="isolated"):
        PROBE._render_held_parent_source(
            _phase1d5_policy_plan(),
            policy,
            dynamic_plt_live_enabled=True,
            dynamic_plt_interposition_enabled=True,
            dynamic_plt_protection_enabled=True,
            resolver_slot_monitor_enabled=True,
            pre_relocation_boundary_plan=boundary,
            resolver_causality_trace_enabled=True,
            startup_singleton_slot_monitor_enabled=True,
            glob_dat_terminal_slot_monitor_enabled=True,
        )


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc unavailable")
def test_rendered_v5d8d_parent_steps_main_path_to_caller(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    main_call_site = object()
    policy = SimpleNamespace(
        policy_sha256="6" * 64,
        libc_main_call_site=main_call_site,
        decoder_spans=(
            SimpleNamespace(
                location=main_call_site,
                raw_sha256="7" * 64,
            ),
        ),
        complete_decoder_graph=True,
    )
    monkeypatch.setattr(
        PROBE,
        "_validated_live_decoder_policy",
        lambda _plan, value, _deadline=None: value,
    )

    source = PROBE._render_held_parent_source(
        _phase1d5_policy_plan(), policy
    )

    for token in (
        "#define LIVE_COLLECTOR_MAIN_PATH_ENABLED 1",
        '#define PROTOCOL_VERSION "v5d8d"',
        'strcmp(fields[0], "BIND_DECODER")',
        'strcmp(fields[0], "COLLECTOR_ROOT_STEP")',
        'strcmp(fields[0], "COLLECTOR_STEP")',
        'send_frame(wire, "COLLECTOR_STOP"',
        'strcmp(fields[0], "STARTUP_GO")',
        "ptrace(PTRACE_SINGLEBLOCK, child, NULL, NULL)",
        "collector_root->snapshot_sha256",
        "(unsigned long)collector_root->current.rbp",
        "collector_root->main_reached",
        "collector_root->caller_reached",
        "expected_caller_call_rip",
        "collector_root.transition_count < 2U",
        "collector_root.transition_count < 3U",
        "collector_root.stepped",
    ):
        assert token in source
    binding = source.split(
        "static int run_decoder_binding_loop(", 1
    )[1].split("static int run_command_loop(", 1)[0]
    assert binding.index('strcmp(fields[0], "BIND_DECODER")') < (
        binding.index('strcmp(fields[0], "COLLECTOR_ROOT_STEP")')
    ) < binding.index('strcmp(fields[0], "COLLECTOR_STEP")') < (
        binding.index('strcmp(fields[0], "STARTUP_GO")')
    )
    assert binding.count("ptrace(PTRACE_SINGLEBLOCK, child, NULL, NULL)") == 2
    assert "strcmp(\n                        fields[6], collector_root->snapshot_sha256)" in binding

    result = subprocess.run(
        [
            "gcc", "-x", "c", "-std=c11", "-Wall", "-Wextra",
            "-Werror", "-pedantic", "-O2", "-fno-omit-frame-pointer",
            "-fsyntax-only", "-",
        ],
        input=source,
        text=True,
        capture_output=True,
        check=False,
        timeout=10.0,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert result.stderr == ""

    preprocessed = subprocess.run(
        ["gcc", "-x", "c", "-std=c11", "-E", "-P", "-"],
        input=source,
        text=True,
        capture_output=True,
        check=False,
        timeout=10.0,
    )
    assert preprocessed.returncode == 0, preprocessed.stderr
    caller_phase = preprocessed.stdout.split(
        'phase = "caller-breakpoint";', 1
    )[1].split('phase = "call-breakpoint";', 1)[0]
    assert "PTRACE_CONT" not in caller_phase
    assert "PTRACE_SINGLEBLOCK" in caller_phase


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc unavailable")
def test_rendered_v5d8e_parent_pairs_syscalls_and_guards_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    main_call_site = object()
    policy = SimpleNamespace(
        policy_sha256="6" * 64,
        libc_main_call_site=main_call_site,
        decoder_spans=(SimpleNamespace(
            location=main_call_site,
            raw_sha256="7" * 64,
        ),),
        complete_decoder_graph=True,
    )
    monkeypatch.setattr(
        PROBE,
        "_validated_live_decoder_policy",
        lambda _plan, value, _deadline=None: value,
    )

    source = PROBE._render_held_parent_source(
        _phase1d5_policy_plan(),
        policy,
        startup_syscall_enabled=True,
    )

    for token in (
        "#define LIVE_STARTUP_SYSCALL_ENABLED 1",
        '#define PROTOCOL_VERSION "v5d8e"',
        'strcmp(fields[0], "COLLECTOR_SYSCALL_STEP")',
        'strcmp(fields[0], "SYSCALL_EXIT_GO")',
        'send_frame(wire, "SYSCALL_ENTRY"',
        'send_frame(wire, "SYSCALL_EXIT"',
        "PTRACE_GET_SYSCALL_INFO",
        "PTRACE_EVENT_SECCOMP",
        "PTRACE_SYSCALL",
        "BOOTSTRAP_SYSCALL_COUNT 28U",
        "collect_bootstrap_syscalls_to_root",
        'send_frame(&wire, "BOOTSTRAP_SYSCALLS"',
        "STARTUP_SYSCALL_COUNT 102U",
        "STARTUP_SYSCALL_TRACE_TAG 0x0d8eU",
        "wait_singleblock_or_seccomp_stop",
        "collector_root->syscall_pending",
        "collector_root->syscall_count",
    ):
        assert token in source

    result = subprocess.run(
        [
            "gcc", "-x", "c", "-std=c11", "-Wall", "-Wextra",
            "-Werror", "-pedantic", "-O2", "-fno-omit-frame-pointer",
            "-fsyntax-only", "-",
        ],
        input=source,
        text=True,
        capture_output=True,
        check=False,
        timeout=10.0,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert result.stderr == ""

    preprocessed = subprocess.run(
        ["gcc", "-x", "c", "-std=c11", "-E", "-P", "-"],
        input=source,
        text=True,
        capture_output=True,
        check=False,
        timeout=10.0,
    )
    assert preprocessed.returncode == 0, preprocessed.stderr
    app_exec = preprocessed.stdout.split(
        'phase = "app-exec";', 1
    )[1].split('phase = "startup-root-entry";', 1)[0]
    root_entry = preprocessed.stdout.split(
        'phase = "startup-root-entry";', 1
    )[1].split('phase = "decoder-root-evidence";', 1)[0]
    root_evidence = preprocessed.stdout.split(
        'phase = "decoder-root-evidence";', 1
    )[1].split('phase = "decoder-bind";', 1)[0]
    assert "continue_tagged_app_exec(child, wire.deadline_ns)" in app_exec
    assert "collect_bootstrap_syscalls_to_root(" in root_entry
    assert root_evidence.index('"BOOTSTRAP_SYSCALLS"') < (
        root_evidence.index('"BOOT_READY"')
    )


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc unavailable")
def test_rendered_v5d8f_parent_binds_identity_and_rejects_non_trace_stops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    main_call_site = object()
    policy = SimpleNamespace(
        policy_sha256="6" * 64,
        libc_main_call_site=main_call_site,
        decoder_spans=(SimpleNamespace(
            location=main_call_site,
            raw_sha256="7" * 64,
        ),),
        complete_decoder_graph=True,
    )
    monkeypatch.setattr(
        PROBE,
        "_validated_live_decoder_policy",
        lambda _plan, value, _deadline=None: value,
    )

    source = PROBE._render_held_parent_source(
        _phase1d5_policy_plan(),
        policy,
        zero_syscall_session_enabled=True,
    )

    for token in (
        "#define LIVE_ZERO_SYSCALL_SESSION_ENABLED 1",
        '#define PROTOCOL_VERSION "v5d8f"',
        'send_frame(wire, "PARENT_ID"',
        "session_binding_sha256",
        "collector_root->protected_reached",
        "collector_root->target_call_before",
        "preexecuted_before",
        "wait_exact_trace_stop(",
    ):
        assert token in source

    result = subprocess.run(
        [
            "gcc", "-x", "c", "-std=c11", "-Wall", "-Wextra",
            "-Werror", "-pedantic", "-O2", "-fno-omit-frame-pointer",
            "-fsyntax-only", "-",
        ],
        input=source,
        text=True,
        capture_output=True,
        check=False,
        timeout=10.0,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert result.stderr == ""

    preprocessed = subprocess.run(
        ["gcc", "-x", "c", "-std=c11", "-E", "-P", "-"],
        input=source,
        text=True,
        capture_output=True,
        check=False,
        timeout=10.0,
    )
    assert preprocessed.returncode == 0, preprocessed.stderr
    decoder_loop = preprocessed.stdout.split(
        "static int run_decoder_binding_loop", 1
    )[1].split("static int run_command_loop", 1)[0]
    assert "wait_exact_trace_stop(" in decoder_loop
    assert "wait_singleblock_or_seccomp_stop(" not in decoder_loop
    assert "PTRACE_CONT" not in decoder_loop
    caller_phase = preprocessed.stdout.split(
        'phase = "caller-breakpoint";', 1
    )[1].split('phase = "call-breakpoint";', 1)[0]
    assert "PTRACE_CONT" not in caller_phase
    assert "PTRACE_SINGLEBLOCK" not in caller_phase
    trusted_call = preprocessed.stdout.split(
        'if (strcmp(fields[0], "TRUSTED_CALL") == 0)', 1
    )[1].split('if (strcmp(fields[0], "SINGLEBLOCK") == 0)', 1)[0]
    assert "PTRACE_SINGLEBLOCK" not in trusted_call


def test_v5d8f_render_requires_complete_graph_and_exclusive_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy = SimpleNamespace(complete_decoder_graph=False)
    monkeypatch.setattr(
        PROBE,
        "_validated_live_decoder_policy",
        lambda _plan, value, _deadline=None: value,
    )

    with pytest.raises(ValueError, match="complete decoder graph"):
        PROBE._render_held_parent_source(
            _phase1d5_policy_plan(),
            policy,
            zero_syscall_session_enabled=True,
        )
    policy.complete_decoder_graph = True
    with pytest.raises(ValueError, match="exclusive"):
        PROBE._render_held_parent_source(
            _phase1d5_policy_plan(),
            policy,
            startup_syscall_enabled=True,
            zero_syscall_session_enabled=True,
        )


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc unavailable")
def test_rendered_v5d8g_emits_current_run_d8h_rows_before_decoder_resume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from strict_c_pipeline.src.verification.forward_edge_pre_root_syscall import (
        load_phase1d5_pre_root_syscall_policy,
    )

    main_call_site = object()
    decoder_policy = SimpleNamespace(
        policy_sha256="6" * 64,
        libc_main_call_site=main_call_site,
        decoder_spans=(SimpleNamespace(
            location=main_call_site,
            raw_sha256="7" * 64,
        ),),
        complete_decoder_graph=True,
    )
    monkeypatch.setattr(
        PROBE,
        "_validated_live_decoder_policy",
        lambda _plan, value, _deadline=None: value,
    )
    policy = load_phase1d5_pre_root_syscall_policy()

    source = PROBE._render_held_parent_source(
        _phase1d5_policy_plan(),
        decoder_policy,
        zero_syscall_session_enabled=True,
        current_run_pre_root_policy=policy,
        startup_syscall_calibration_enabled=True,
    )

    for token in (
        "#define LIVE_CURRENT_RUN_PRE_ROOT_ENABLED 1",
        '#define PROTOCOL_VERSION "v5d8g"',
        policy.policy_sha256,
        'send_frame(wire, "PRE_ROOT_SYSCALL_BEGIN"',
        'send_frame(wire, "PRE_ROOT_SYSCALL_ROW"',
        'send_frame(wire, "PRE_ROOT_SYSCALL_END"',
    ):
        assert token in source
    current_run_call = """emit_current_run_pre_root_syscalls(
                &wire,"""
    decoder_call = "decoder_loop_result = run_decoder_binding_loop("
    assert source.count(current_run_call) == 1
    assert source.count(decoder_call) == 1
    assert source.index(current_run_call) < source.index(decoder_call)

    result = subprocess.run(
        [
            "gcc", "-x", "c", "-std=c11", "-Wall", "-Wextra",
            "-Werror", "-pedantic", "-O2", "-fno-omit-frame-pointer",
            "-fsyntax-only", "-",
        ],
        input=source,
        text=True,
        capture_output=True,
        check=False,
        timeout=10.0,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert result.stderr == ""


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc unavailable")
def test_rendered_v5d8h_adds_strict_typed_collector_without_changing_v5d8g(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from strict_c_pipeline.src.verification.forward_edge_pre_root_syscall import (
        load_phase1d5_pre_root_syscall_policy,
    )

    main_call_site = object()
    decoder_policy = SimpleNamespace(
        policy_sha256="6" * 64,
        libc_main_call_site=main_call_site,
        decoder_spans=(SimpleNamespace(
            location=main_call_site,
            raw_sha256="7" * 64,
        ),),
        complete_decoder_graph=True,
    )
    monkeypatch.setattr(
        PROBE,
        "_validated_live_decoder_policy",
        lambda _plan, value, _deadline=None: value,
    )
    policy = load_phase1d5_pre_root_syscall_policy()
    arguments = dict(
        zero_syscall_session_enabled=True,
        current_run_pre_root_policy=policy,
        startup_syscall_calibration_enabled=True,
    )
    historical = PROBE._render_held_parent_source(
        _phase1d5_policy_plan(), decoder_policy, **arguments,
    )
    explicit_historical = PROBE._render_held_parent_source(
        _phase1d5_policy_plan(), decoder_policy,
        typed_collector_enabled=False, **arguments,
    )
    source = PROBE._render_held_parent_source(
        _phase1d5_policy_plan(), decoder_policy,
        typed_collector_enabled=True, **arguments,
    )

    assert historical == explicit_historical
    assert '#define PROTOCOL_VERSION "v5d8g"' in historical
    assert "LIVE_TYPED_COLLECTOR_ENABLED" not in historical
    assert source.count("#define LIVE_TYPED_COLLECTOR_ENABLED 1") == 1
    assert source.count('#define PROTOCOL_VERSION "v5d8h"') == 1
    assert '#define PROTOCOL_VERSION "v5d8g"' not in source
    assert "char *fields[64];" in source
    assert "enum typed_collector_state" in source
    assert "TYPED_WAIT_BOUND_ACK" in source
    assert "TYPED_READY" in source
    assert "TYPED_CAPTURED" in source
    for kind in (
        "TYPED_COLLECTOR_BIND",
        "TYPED_COLLECTOR_BOUND",
        "TYPED_COLLECTOR_BOUND_ACK",
        "TYPED_COLLECTOR_PRE_REGS",
        "TYPED_COLLECTOR_REGS",
        "TYPED_COLLECTOR_SINGLEBLOCK",
        "TYPED_COLLECTOR_SINGLESTEP",
        "TYPED_COLLECTOR_STOP",
        "TYPED_COLLECTOR_FINISH",
        "TYPED_COLLECTOR_FINISHED",
    ):
        assert kind in source
    for token in (
        "memcmp(\n                        &before_resume, &captured, sizeof(captured))",
        "wait_exact_trace_stop(\n                        child, 0U, 0, wire->deadline_ns)",
        "single_step ? PTRACE_SINGLESTEP : PTRACE_SINGLEBLOCK",
        "capture_token",
        "capture_chain_sha256",
        "last_ticket_sha256",
        "resume_count",
        "completed_block_count",
        "kill_reap_absent(",
        'typed_append_text(\n                        payload, sizeof(payload), &used, "5")',
        'typed_append_text(\n                        payload, sizeof(payload), &used, "2")',
        'typed_append_text(\n                        payload, sizeof(payload), &used, "0")',
    ):
        assert token in source
    typed_start = source.index("enum typed_collector_state")
    typed_end = source.index(
        "static int run_decoder_binding_loop(", typed_start,
    )
    typed_loop = source[typed_start:typed_end]
    assert "PTRACE_CONT" not in typed_loop
    assert typed_loop.count("char *fields[64];") == 1
    assert source.index('send_frame(wire, "PRE_ROOT_SYSCALL_BEGIN"') < (
        source.index("decoder_loop_result = run_decoder_binding_loop(")
    )

    result = subprocess.run(
        [
            "gcc", "-x", "c", "-std=c11", "-Wall", "-Wextra",
            "-Werror", "-pedantic", "-O2", "-fno-omit-frame-pointer",
            "-fsyntax-only", "-",
        ],
        input=source,
        text=True,
        capture_output=True,
        check=False,
        timeout=10.0,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert result.stderr == ""


def test_typed_collector_render_requires_exact_v5d8h_prerequisites(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from strict_c_pipeline.src.verification.forward_edge_pre_root_syscall import (
        load_phase1d5_pre_root_syscall_policy,
    )

    main_call_site = object()
    complete = SimpleNamespace(
        policy_sha256="6" * 64,
        libc_main_call_site=main_call_site,
        decoder_spans=(SimpleNamespace(
            location=main_call_site,
            raw_sha256="7" * 64,
        ),),
        complete_decoder_graph=True,
    )
    incomplete = SimpleNamespace(
        policy_sha256="6" * 64,
        libc_main_call_site=main_call_site,
        decoder_spans=complete.decoder_spans,
        complete_decoder_graph=False,
    )
    monkeypatch.setattr(
        PROBE,
        "_validated_live_decoder_policy",
        lambda _plan, value, _deadline=None: value,
    )
    policy = load_phase1d5_pre_root_syscall_policy()
    plan = _phase1d5_policy_plan()

    with pytest.raises(ValueError, match="exactly bool"):
        PROBE._render_held_parent_source(
            plan, complete, typed_collector_enabled=1,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="complete current-run"):
        PROBE._render_held_parent_source(
            plan, complete, typed_collector_enabled=True,
        )
    with pytest.raises(ValueError, match="complete current-run"):
        PROBE._render_held_parent_source(
            plan, incomplete,
            zero_syscall_session_enabled=True,
            current_run_pre_root_policy=policy,
            startup_syscall_calibration_enabled=True,
            typed_collector_enabled=True,
        )


def test_run_held_trace_propagates_and_handles_typed_collector_opt_in() -> None:
    signature = inspect.signature(PROBE.run_held_trace)
    assert signature.parameters["typed_collector"].default is False
    held = inspect.getsource(PROBE.run_held_trace)

    for token in (
        "typed_collector_enabled=typed_collector",
        "typed_collector=typed_collector",
        "_typed_collector_result_evidence(transport_result)",
        "CurrentRunZeroSyscallSessionInputs",
        '"typed collector must be exactly bool"',
        '"current_run_pre_root_policy_match_bound": True',
        '"cleanup_evidence"',
    ):
        assert token in held
    with pytest.raises(RuntimeError, match="wrong exact result"):
        PROBE._typed_collector_result_evidence(SimpleNamespace())


def test_typed_result_keeps_terminal_block_and_live_byte_hashes_distinct() -> None:
    from strict_c_pipeline.src.verification.forward_edge_live_transport import (
        LiveTraceCleanupEvidence,
        TypedCollectorHostBridgeResult,
    )
    from strict_c_pipeline.src.verification.forward_edge_typed_collector_trace import (
        TypedCollectorStopState,
        TypedCollectorTraceResult,
    )

    trace = object.__new__(TypedCollectorTraceResult)
    values = {
        "snapshot_sha256": "1" * 64,
        "session_binding_sha256": "2" * 64,
        "initial_stop": TypedCollectorStopState(7, 0x1000, 0x2000, 0x3000, True),
        "final_stop": TypedCollectorStopState(7, 0x1000, 0x2000, 0x3000, True),
        "resume_count": 0,
        "completed_block_count": 0,
        "transcript_sha256": "3" * 64,
        "terminal_block_sha256": "4" * 64,
        "schema_version": 2,
        "backend": "typed-test",
        "resume_stop_contract_bound": True,
        "typed_stack_effect_program_bound": True,
        "instruction_local_inputs_evaluated": True,
        "live_collector_provenance_bound": False,
        "gap_free_history": False,
        "confinement_complete": False,
        "non_authoritative": True,
        "verifier_authority": False,
        "rollout_authority": False,
        "_provenance": object(),
    }
    for name, value in values.items():
        object.__setattr__(trace, name, value)
    result = TypedCollectorHostBridgeResult(
        "1" * 64,
        "2" * 64,
        8,
        9,
        (),
        (),
        b"\xf4",
        trace,
        0,
        0,
        LiveTraceCleanupEvidence(True, True, True, True),
    )

    evidence = PROBE._typed_collector_result_evidence(result)

    assert evidence["typed_collector_terminal_block_sha256"] == "4" * 64
    assert evidence["typed_collector_terminal_live_bytes_sha256"] == (
        hashlib.sha256(b"\xf4").hexdigest()
    )
    assert evidence["typed_collector_terminal_block_sha256"] != (
        evidence["typed_collector_terminal_live_bytes_sha256"]
    )


def test_v5d8e_render_requires_complete_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy = SimpleNamespace(complete_decoder_graph=False)
    monkeypatch.setattr(
        PROBE,
        "_validated_live_decoder_policy",
        lambda _plan, value, _deadline=None: value,
    )

    with pytest.raises(ValueError, match="complete decoder graph"):
        PROBE._render_held_parent_source(
            _phase1d5_policy_plan(),
            policy,
            startup_syscall_enabled=True,
        )


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc unavailable")
def test_rendered_root_marked_syscall_calibration_is_graphless_and_warning_clean(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    main_call_site = object()
    policy = SimpleNamespace(
        policy_sha256="6" * 64,
        libc_main_call_site=main_call_site,
        decoder_spans=(SimpleNamespace(
            location=main_call_site,
            raw_sha256="7" * 64,
        ),),
        complete_decoder_graph=False,
    )
    monkeypatch.setattr(
        PROBE,
        "_validated_live_decoder_policy",
        lambda _plan, value, _deadline=None: value,
    )

    source = PROBE._render_held_parent_source(
        _phase1d5_policy_plan(),
        policy,
        startup_syscall_calibration_enabled=True,
    )

    for token in (
        "#define LIVE_STARTUP_SYSCALL_CALIBRATION_ENABLED 1",
        '#define PROTOCOL_VERSION "v5d1"',
        "STARTUP_SYSCALL_CALIBRATION_CAP 256U",
        "collect_calibration_until_hardware",
        "bind_startup_syscall_calibration_site",
        'strcmp(site_map->permissions, "r-xp")',
        '"/proc/%ld/map_files/%lx-%lx"',
        "instruction_file_offset",
        "pread(",
        "CMODELS_STARTUP_SYSCALL_CALIBRATION_V2",
        'pre_root != 0 ? "PRE" : "POST"',
        "\\t%s_BEGIN",
        "PTRACE_GET_SYSCALL_INFO",
        "PTRACE_SYSCALL",
        "require_unconfined_calibration_parent_credentials",
        "install_calibration_outer_allow_filter",
        "SECCOMP_RET_ALLOW",
        "PROTECTED_START",
        "PROTECTED_CLEAR",
    ):
        assert token in source
    assert "#define LIVE_STARTUP_SYSCALL_ENABLED 1" not in source

    result = subprocess.run(
        [
            "gcc", "-x", "c", "-std=c11", "-Wall", "-Wextra",
            "-Werror", "-pedantic", "-O2", "-fno-omit-frame-pointer",
            "-fsyntax-only", "-",
        ],
        input=source,
        text=True,
        capture_output=True,
        check=False,
        timeout=10.0,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert result.stderr == ""

    capture_source = PROBE._render_held_parent_source(
        _phase1d5_policy_plan(),
        policy,
        startup_syscall_calibration_enabled=True,
        pre_root_history_capture_enabled=True,
    )
    for token in (
        "#define LIVE_PRE_ROOT_HISTORY_CAPTURE_ENABLED 1",
        "PTRACE_SINGLEBLOCK",
        "complete_pre_root_counted_loop",
        "complete_pre_root_sanitizer_batch_loop",
        "complete_pre_root_sanitizer_item_loop",
        "CMODELS_PRE_ROOT_HISTORY_V1",
        '"counted_loop"',
        "UINT64_C(0xd9360)",
        "UINT64_C(0xd0798)",
        "UINT64_C(0xd07d0)",
    ):
        assert token in capture_source
    assert "CMODELS_PRE_ROOT_HISTORY_V1" not in PROBE.HELD_PARENT_SOURCE
    capture_compile = subprocess.run(
        [
            "gcc", "-x", "c", "-std=c11", "-Wall", "-Wextra",
            "-Werror", "-pedantic", "-O2", "-fno-omit-frame-pointer",
            "-fsyntax-only", "-",
        ],
        input=capture_source,
        text=True,
        capture_output=True,
        check=False,
        timeout=10.0,
    )
    assert capture_compile.returncode == 0, capture_compile.stderr
    assert capture_compile.stdout == ""
    assert capture_compile.stderr == ""

    counted_source = PROBE._render_held_parent_source(
        _phase1d5_policy_plan(),
        policy,
        startup_syscall_calibration_enabled=True,
        pre_root_history_capture_enabled=True,
        pre_root_counted_capture=True,
    )
    assert "CMODELS_PRE_ROOT_COUNTED_EVOLUTION_V1" in counted_source
    assert "emit_pre_root_counted_evolution" in counted_source
    counted_compile = subprocess.run(
        [
            "gcc", "-x", "c", "-std=c11", "-Wall", "-Wextra",
            "-Werror", "-pedantic", "-O2", "-fno-omit-frame-pointer",
            "-fsyntax-only", "-",
        ],
        input=counted_source,
        text=True,
        capture_output=True,
        check=False,
        timeout=10.0,
    )
    assert counted_compile.returncode == 0, counted_compile.stderr
    assert counted_compile.stdout == ""
    assert counted_compile.stderr == ""

    with pytest.raises(ValueError, match="mutually exclusive"):
        PROBE._render_held_parent_source(
            _phase1d5_policy_plan(),
            policy,
            startup_syscall_enabled=True,
            startup_syscall_calibration_enabled=True,
        )
    policy.complete_decoder_graph = True
    with pytest.raises(ValueError, match="graphless diagnostic lane"):
        PROBE._render_held_parent_source(
            _phase1d5_policy_plan(),
            policy,
            startup_syscall_calibration_enabled=True,
        )


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc unavailable")
def test_rendered_indirect_target_capture_is_warning_clean(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    main_call_site = object()
    policy = SimpleNamespace(
        policy_sha256="6" * 64,
        libc_main_call_site=main_call_site,
        decoder_spans=(SimpleNamespace(
            location=main_call_site,
            raw_sha256="7" * 64,
        ),),
        complete_decoder_graph=False,
    )
    operand = SimpleNamespace(
        terminator="jump_indirect",
        operand_kind="register",
        register_index=0,
        base_register_index=None,
        index_register_index=None,
        scale=1,
        displacement=0,
        rip_relative=False,
    )
    source = SimpleNamespace(object_index=0)
    target = SimpleNamespace(object_index=0)
    site = SimpleNamespace(
        location=source,
        file_offset=4096,
        raw_bytes=b"\xff\xe0",
        operand=operand,
    )
    route = SimpleNamespace(
        source_location=source,
        source_file_offset=4096,
        target_location=target,
        target_file_offset=4112,
        indirect_site_id=0,
    )
    registry = SimpleNamespace(
        sites=(site,),
        routes=(route,),
        registry_sha256="8" * 64,
        path_binding_sha256="9" * 64,
    )
    monkeypatch.setattr(
        PROBE,
        "_validated_live_decoder_policy",
        lambda _plan, value, _deadline=None: value,
    )
    monkeypatch.setattr(
        PROBE,
        "_validated_pre_root_indirect_registry",
        lambda _plan, value: value,
    )

    rendered = PROBE._render_held_parent_source(
        _phase1d5_policy_plan(),
        policy,
        startup_syscall_calibration_enabled=True,
        pre_root_history_capture_enabled=True,
        pre_root_indirect_registry=registry,
    )

    for token in (
        "CMODELS_PRE_ROOT_INDIRECT_TARGET_V1",
        "PRE_ROOT_INDIRECT_SITES",
        "pre_root_indirect_finish",
        "emit_pre_root_indirect_observation",
    ):
        assert token in rendered
    result = subprocess.run(
        [
            "gcc", "-x", "c", "-std=c11", "-Wall", "-Wextra",
            "-Werror", "-pedantic", "-O2", "-fno-omit-frame-pointer",
            "-fsyntax-only", "-",
        ],
        input=rendered,
        text=True,
        capture_output=True,
        check=False,
        timeout=10.0,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert result.stderr == ""


def test_pre_root_evolution_normalizers_load_their_own_contracts() -> None:
    with pytest.raises(RuntimeError, match="R13 capture dependencies"):
        PROBE._normalize_pre_root_r13_evolution_capture({}, history={})
    with pytest.raises(RuntimeError, match="indirect dependencies"):
        PROBE._normalize_pre_root_indirect_target_capture(
            {},
            plan=SimpleNamespace(live_object_policy=None),
            object_seal=None,
            decoder_seal=None,
            decoder_seal_bytes=b"",
            history={},
            indirect_registry=None,
        )


@pytest.mark.skipif(
    shutil.which("gcc") is None
    or sys.platform != "linux"
    or os.uname().machine != "x86_64",
    reason="host Linux x86-64 GCC/ptrace unavailable",
)
def test_tracee_memory_read_ends_at_unmapped_page_without_crossing(
    tmp_path: Path,
) -> None:
    """Pin aligned PTRACE_PEEKDATA reads without privileged map_files access."""
    (tmp_path / "held_parent.c").write_text(
        PROBE.HELD_PARENT_SOURCE,
        encoding="utf-8",
    )
    harness = tmp_path / "tracee_memory_harness.c"
    binary = tmp_path / "tracee_memory_harness"
    harness.write_text(
        r'''
#define _GNU_SOURCE 1
#include <sys/mman.h>

#define main held_parent_program_main
#include "held_parent.c"
#undef main

int main(void) {
    unsigned char expected[2] = {0x0fU, 0x05U};
    unsigned char observed[2] = {0U, 0U};
    long page_value = sysconf(_SC_PAGESIZE);
    unsigned char *mapping;
    pid_t child;
    int status = 0;
    int read_result;
    if (page_value <= 0) {
        return 10;
    }
    mapping = mmap(
        NULL, (size_t)page_value * 2U, PROT_READ | PROT_WRITE,
        MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mapping == MAP_FAILED
            || munmap(mapping + page_value, (size_t)page_value) != 0) {
        return 11;
    }
    memcpy(mapping + page_value - 2, expected, sizeof(expected));
    child = fork();
    if (child < 0) {
        return 12;
    }
    if (child == 0) {
        if (ptrace(PTRACE_TRACEME, 0, NULL, NULL) != 0
                || raise(SIGSTOP) != 0) {
            _exit(80);
        }
        _exit(81);
    }
    if (waitpid(child, &status, __WALL) != child
            || !WIFSTOPPED(status) || WSTOPSIG(status) != SIGSTOP) {
        (void)kill(child, SIGKILL);
        return 13;
    }
    read_result = read_tracee_memory(
        child, (uint64_t)(uintptr_t)(mapping + page_value - 2),
        sizeof(observed), observed);
    (void)ptrace(PTRACE_KILL, child, NULL, NULL);
    (void)kill(child, SIGKILL);
    if (waitpid(child, &status, __WALL) != child) {
        return 14;
    }
    errno = 0;
    if (waitpid(child, &status, __WALL | WNOHANG) != -1
            || errno != ECHILD) {
        return 15;
    }
    return read_result == 0
           && memcmp(observed, expected, sizeof(expected)) == 0 ? 0 : 16;
}
''',
        encoding="utf-8",
    )
    compile_result = subprocess.run(
        [
            "gcc", "-std=c11", "-Wall", "-Wextra", "-Werror",
            "-pedantic", "-O2", str(harness), "-o", str(binary),
        ],
        text=True,
        capture_output=True,
        check=False,
        timeout=10.0,
    )
    assert compile_result.returncode == 0, compile_result.stderr
    assert compile_result.stdout == ""
    assert compile_result.stderr == ""
    run_result = subprocess.run(
        [str(binary)],
        text=True,
        capture_output=True,
        check=False,
        timeout=5.0,
    )
    assert run_result.returncode == 0, run_result.stderr
    assert run_result.stdout == ""
    assert run_result.stderr == ""


@pytest.mark.skipif(
    shutil.which("gcc") is None
    or sys.platform != "linux"
    or os.uname().machine != "x86_64",
    reason="host Linux x86-64 GCC/ptrace unavailable",
)
def test_counted_loop_exit_breakpoint_restores_and_completes(
    tmp_path: Path,
) -> None:
    """Exercise the exact continue, exit-stop, restore, and RIP-rewind path."""
    (tmp_path / "held_parent.c").write_text(
        PROBE.HELD_PARENT_SOURCE,
        encoding="utf-8",
    )
    helper_source = PROBE._PRE_RELOCATION_BOUNDARY_PARENT_SOURCE
    (tmp_path / "counted_helpers.c").write_text(
        helper_source[
            helper_source.index("static int install_software_breakpoint("):
            helper_source.index("static int capture_pre_relocation_boundary(")
        ],
        encoding="utf-8",
    )
    harness = tmp_path / "counted_loop_harness.c"
    binary = tmp_path / "counted_loop_harness"
    harness.write_text(
        r'''
#define _GNU_SOURCE 1

#define main held_parent_program_main
#include "held_parent.c"
#undef main
#include "counted_helpers.c"

static volatile unsigned char counted_bytes[4096];

__attribute__((noinline)) static void counted_exit(void) {
    counted_bytes[0] ^= 1U;
}

int main(void) {
    pid_t child;
    int status = 0;
    int trap_code = 0;
    struct user_regs_struct registers;
    unsigned long original_word = 0UL;
    unsigned long exit_address = (unsigned long)(uintptr_t)&counted_exit;
    uint64_t deadline = monotonic_ns() + UINT64_C(5000000000);
    child = fork();
    if (child < 0) {
        return 10;
    }
    if (child == 0) {
        size_t index;
        if (ptrace(PTRACE_TRACEME, 0, NULL, NULL) != 0
                || raise(SIGSTOP) != 0) {
            _exit(80);
        }
        for (index = 0U; index < sizeof(counted_bytes); ++index) {
            counted_bytes[index] = (unsigned char)index;
        }
        counted_exit();
        _exit(counted_bytes[0] == 1U ? 0 : 81);
    }
    if (waitpid(child, &status, __WALL) != child
            || !WIFSTOPPED(status) || WSTOPSIG(status) != SIGSTOP
            || install_software_breakpoint(
                child, exit_address, &original_word) != 0
            || ptrace(PTRACE_CONT, child, NULL, NULL) != 0
            || wait_software_breakpoint(
                child, exit_address, deadline, &registers, &trap_code) != 0
            || (trap_code != TRAP_BRKPT && trap_code != SI_KERNEL)
            || restore_software_breakpoint(
                child, exit_address, original_word) != 0) {
        (void)ptrace(PTRACE_KILL, child, NULL, NULL);
        (void)kill(child, SIGKILL);
        (void)waitpid(child, &status, __WALL);
        return 11;
    }
    registers.rip = exit_address;
    if (ptrace(PTRACE_SETREGS, child, NULL, &registers) != 0
            || ptrace(PTRACE_CONT, child, NULL, NULL) != 0
            || waitpid(child, &status, __WALL) != child
            || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        (void)ptrace(PTRACE_KILL, child, NULL, NULL);
        (void)kill(child, SIGKILL);
        (void)waitpid(child, &status, __WALL);
        return 12;
    }
    errno = 0;
    return waitpid(child, &status, __WALL | WNOHANG) == -1
           && errno == ECHILD ? 0 : 13;
}
''',
        encoding="utf-8",
    )
    compile_result = subprocess.run(
        [
            "gcc", "-std=c11", "-Wall", "-Wextra", "-Werror",
            "-pedantic", "-O2", "-fno-omit-frame-pointer",
            str(harness), "-o", str(binary),
        ],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=False,
        timeout=10.0,
    )
    assert compile_result.returncode == 0, compile_result.stderr
    run_result = subprocess.run(
        [str(binary)],
        text=True,
        capture_output=True,
        check=False,
        timeout=10.0,
    )
    assert run_result.returncode == 0, run_result.stderr
    assert run_result.stdout == ""
    assert run_result.stderr == ""


@pytest.mark.skipif(
    os.environ.get("STRICT_C_LIVE_DOCKER_TESTS") != "1",
    reason="set STRICT_C_LIVE_DOCKER_TESTS=1 for the live binder harness",
)
def test_live_startup_syscall_binder_rejects_hostile_maps_and_cleans_up(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Exercise the real stop-time binder with production container caps."""
    main_call_site = object()
    policy = SimpleNamespace(
        policy_sha256="6" * 64,
        libc_main_call_site=main_call_site,
        decoder_spans=(SimpleNamespace(
            location=main_call_site,
            raw_sha256="7" * 64,
        ),),
        complete_decoder_graph=False,
    )
    monkeypatch.setattr(
        PROBE,
        "_validated_live_decoder_policy",
        lambda _plan, value, _deadline=None: value,
    )
    parent_source = PROBE._render_held_parent_source(
        _phase1d5_policy_plan(),
        policy,
        startup_syscall_calibration_enabled=True,
    )
    (tmp_path / "held_parent.c").write_text(parent_source, encoding="utf-8")
    (tmp_path / "binder_harness.c").write_text(
        r'''
#define _GNU_SOURCE 1
#include <sys/mman.h>

#define main held_parent_program_main
#include "held_parent.c"
#undef main

enum binder_case {
    BINDER_VALID = 0,
    BINDER_PAGE_END = 1,
    BINDER_ANONYMOUS = 2,
    BINDER_NON_EXECUTABLE = 3,
    BINDER_STALE_IDENTITY = 4,
    BINDER_PRIVATE_COW = 5,
    BINDER_SHORT_HELD_FILE = 6
};

static int binder_test_fd_count(void) {
    DIR *directory = opendir("/proc/self/fd");
    struct dirent *entry;
    int count = 0;
    if (directory == NULL) {
        return -1;
    }
    errno = 0;
    while ((entry = readdir(directory)) != NULL) {
        if (entry->d_name[0] != '.') {
            ++count;
        }
    }
    if (errno != 0 || closedir(directory) != 0) {
        return -1;
    }
    return count;
}

static int binder_test_reap(pid_t child) {
    int status = 0;
    pid_t waited;
    if (child <= 0) {
        return 0;
    }
    (void)ptrace(PTRACE_KILL, child, NULL, NULL);
    (void)kill(child, SIGKILL);
    do {
        waited = waitpid(child, &status, __WALL);
    } while (waited < 0 && errno == EINTR);
    if (waited != child) {
        return -1;
    }
    errno = 0;
    return waitpid(child, &status, __WALL | WNOHANG) == -1
           && errno == ECHILD ? 0 : -1;
}

static int binder_test_case(enum binder_case test_case) {
    char path[] = "/tmp/cmodels-binder-XXXXXX";
    struct held_object_evidence evidence;
    struct __ptrace_syscall_info entry;
    struct startup_syscall_calibration_row row;
    struct startup_syscall_calibration_row sentinel;
    long page_value = sysconf(_SC_PAGESIZE);
    size_t file_size;
    size_t site_offset;
    size_t held_byte_count;
    unsigned char syscall_bytes[2] = {0x0fU, 0x05U};
    unsigned long instruction_pointer = 0UL;
    pid_t child = -1;
    int descriptor = -1;
    int address_pipe[2] = {-1, -1};
    int status = 0;
    int before_fds;
    int after_fds;
    int descriptor_flags;
    int status_flags;
    int bind_result;
    int expected_success;
    int result = -1;
    struct stat descriptor_before;
    struct stat descriptor_after;
    size_t index;

    if (page_value <= 0) {
        return -1;
    }
    site_offset = test_case == BINDER_PAGE_END
        ? (size_t)page_value - 2U : 64U;
    file_size = test_case == BINDER_SHORT_HELD_FILE
        ? site_offset + 1U : (size_t)page_value;
    held_byte_count = test_case == BINDER_SHORT_HELD_FILE ? 1U : 2U;
    descriptor = mkstemp(path);
    if (descriptor < 0
            || ftruncate(descriptor, (off_t)file_size) != 0
            || pwrite(
                descriptor, syscall_bytes, held_byte_count,
                (off_t)site_offset) != (ssize_t)held_byte_count
            || pipe2(address_pipe, O_CLOEXEC) != 0) {
        goto cleanup;
    }
    child = fork();
    if (child < 0) {
        goto cleanup;
    }
    if (child == 0) {
        int flags = MAP_PRIVATE;
        int final_protection = test_case == BINDER_NON_EXECUTABLE
            ? PROT_READ : PROT_READ | PROT_EXEC;
        void *mapping;
        unsigned char *site;
        (void)close(address_pipe[0]);
        if (test_case == BINDER_ANONYMOUS) {
            flags |= MAP_ANONYMOUS;
        }
        if (test_case == BINDER_PAGE_END) {
            mapping = mmap(
                NULL, (size_t)page_value * 2U, PROT_NONE,
                MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (mapping != MAP_FAILED
                    && (mmap(
                        mapping, (size_t)page_value,
                        PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_FIXED, descriptor, 0) != mapping
                        || munmap(
                            (unsigned char *)mapping + page_value,
                            (size_t)page_value) != 0)) {
                _exit(70);
            }
        } else {
            mapping = mmap(
                NULL, (size_t)page_value, PROT_READ | PROT_WRITE,
                flags,
                test_case == BINDER_ANONYMOUS ? -1 : descriptor,
                0);
        }
        if (mapping == MAP_FAILED) {
            _exit(71);
        }
        site = (unsigned char *)mapping + site_offset;
        if (test_case == BINDER_ANONYMOUS
                || test_case == BINDER_SHORT_HELD_FILE) {
            site[0] = syscall_bytes[0];
            site[1] = syscall_bytes[1];
        } else if (test_case == BINDER_PRIVATE_COW) {
            site[0] = 0x90U;
        }
        if (mprotect(mapping, (size_t)page_value, final_protection) != 0) {
            _exit(72);
        }
        instruction_pointer = (unsigned long)(site + 2U);
        if (write(
                address_pipe[1], &instruction_pointer,
                sizeof(instruction_pointer))
                != (ssize_t)sizeof(instruction_pointer)
                || ptrace(PTRACE_TRACEME, 0, NULL, NULL) != 0
                || raise(SIGSTOP) != 0) {
            _exit(73);
        }
        _exit(74);
    }
    (void)close(address_pipe[1]);
    address_pipe[1] = -1;
    if (read(
            address_pipe[0], &instruction_pointer,
            sizeof(instruction_pointer))
            != (ssize_t)sizeof(instruction_pointer)
            || waitpid(child, &status, __WALL) != child
            || !WIFSTOPPED(status) || WSTOPSIG(status) != SIGSTOP) {
        goto cleanup;
    }
    memset(&evidence, 0, sizeof(evidence));
    for (index = 0U; index < MAX_POLICY_OBJECTS; ++index) {
        evidence.objects[index].descriptor = -1;
    }
    evidence.object_count = POLICY_OBJECT_COUNT;
    evidence.objects[0].descriptor = descriptor;
    if (fstat(descriptor, &evidence.objects[0].identity) != 0) {
        goto cleanup;
    }
    if (test_case == BINDER_STALE_IDENTITY
            && fchmod(descriptor, S_IRUSR | S_IWUSR | S_IXUSR) != 0) {
        goto cleanup;
    }
    memset(&entry, 0, sizeof(entry));
    entry.instruction_pointer = (uint64_t)instruction_pointer;
    memset(&sentinel, 0xa5, sizeof(sentinel));
    memcpy(&row, &sentinel, sizeof(row));
    if (fstat(descriptor, &descriptor_before) != 0
            || (descriptor_flags = fcntl(descriptor, F_GETFD)) < 0
            || (status_flags = fcntl(descriptor, F_GETFL)) < 0) {
        goto cleanup;
    }
    before_fds = binder_test_fd_count();
    bind_result = bind_startup_syscall_calibration_site(
        child, &entry, &evidence, &row);
    after_fds = binder_test_fd_count();
    expected_success = test_case == BINDER_VALID
        || test_case == BINDER_PAGE_END;
    if (before_fds < 0 || before_fds != after_fds
            || fstat(descriptor, &descriptor_after) != 0
            || !same_file_stat(&descriptor_before, &descriptor_after)
            || fcntl(descriptor, F_GETFD) != descriptor_flags
            || fcntl(descriptor, F_GETFL) != status_flags
            || (bind_result == 0) != expected_success) {
        goto cleanup;
    }
    if (expected_success) {
        if (row.object_index != 0U
                || row.instruction_file_offset != site_offset
                || row.map_file_offset != 0U
                || (test_case == BINDER_PAGE_END
                    && row.map_start + site_offset + 2U != row.map_end)) {
            goto cleanup;
        }
    } else if (memcmp(&row, &sentinel, sizeof(row)) != 0) {
        goto cleanup;
    }
    result = 0;

cleanup:
    if (binder_test_reap(child) != 0) {
        result = -1;
    }
    if (address_pipe[0] >= 0) {
        (void)close(address_pipe[0]);
    }
    if (address_pipe[1] >= 0) {
        (void)close(address_pipe[1]);
    }
    if (descriptor >= 0) {
        (void)close(descriptor);
    }
    (void)unlink(path);
    return result;
}

int main(void) {
    enum binder_case test_case;
    for (test_case = BINDER_VALID;
            test_case <= BINDER_SHORT_HELD_FILE;
            test_case = (enum binder_case)((int)test_case + 1)) {
        if (binder_test_case(test_case) != 0) {
            return 10 + (int)test_case;
        }
    }
    return 0;
}
''',
        encoding="utf-8",
    )

    deadline = time.monotonic() + 60.0
    cleanup_deadline = deadline + 5.0
    authority = PROBE._resolve_local_docker_authority(deadline)
    docker_prefix = PROBE._docker_prefix(authority)
    image = PROBE._resolve_container_image(
        PROBE._DEFAULT_CONTAINER_IMAGE,
        PROBE._remaining_work_seconds(deadline),
        docker_prefix=docker_prefix,
    )
    owner_token = PROBE.secrets.token_hex(16)
    suffix = owner_token[:12]
    compile_result = PROBE._run_docker(
        [
            *PROBE._DOCKER_ISOLATION_FLAGS,
            "--memory=256m", "--pids-limit=64", "--cpus=1",
            "-u", f"{os.getuid()}:{os.getgid()}",
            "-v", f"{tmp_path}:/src:rw", "-w", "/src",
            "--entrypoint", "gcc", image,
            "-std=c11", "-Wall", "-Wextra", "-Werror", "-pedantic",
            "-O2", "-fno-omit-frame-pointer", "-fsanitize=leak",
            "binder_harness.c", "-o", "binder_harness",
        ],
        name=f"cmodels_binder_build_{suffix}",
        timeout=PROBE._remaining_work_seconds(deadline),
        cleanup_deadline=cleanup_deadline,
        docker_prefix=docker_prefix,
        owner_token=owner_token,
    )
    assert compile_result.returncode == 0, compile_result.stderr
    assert compile_result.stdout == ""
    assert compile_result.stderr == ""
    run_result = PROBE._run_docker(
        [
            *PROBE._DOCKER_ISOLATION_FLAGS,
            "--security-opt=seccomp=unconfined",
            "--cap-add=SYS_PTRACE",
            "--cap-add=CHECKPOINT_RESTORE",
            "-u", "0:0", "--memory=256m", "--pids-limit=64", "--cpus=1",
            "-e", "LSAN_OPTIONS=exitcode=90",
            "-v", f"{tmp_path / 'binder_harness'}:/sbx/harness:ro",
            "--entrypoint", "/sbx/harness", image,
        ],
        name=f"cmodels_binder_run_{suffix}",
        timeout=PROBE._remaining_work_seconds(deadline),
        cleanup_deadline=cleanup_deadline,
        docker_prefix=docker_prefix,
        owner_token=owner_token,
    )
    assert run_result.returncode == 0, (
        f"binder harness rc={run_result.returncode}\n{run_result.stderr}"
    )
    assert run_result.stdout == ""
    assert run_result.stderr == ""


def _startup_syscall_calibration_transcript(
        *, with_post_row: bool = False) -> bytes:
    prefix = PROBE._STARTUP_SYSCALL_CALIBRATION_PREFIX
    rows = [
        f"{prefix}\tPRE_BEGIN\t1",
        f"{prefix}\tPRE_ROW\t0\t700012\t7f00\t0\t0\t1f\tabc"
        "\t200000\t700000\t701000\t1000\t1010\t9"
        "\t0\t1\t2\t3\t4\t5\t3\t0",
        f"{prefix}\tPRE_END\t1",
        f"{prefix}\tROOT\t7\t406d70\t7fff\t8000\t1",
    ]
    if with_post_row:
        rows.extend((
            f"{prefix}\tPOST_BEGIN\t1",
            f"{prefix}\tPOST_ROW\t0\t700022\t7ef0\t0\t0\t1f\tabc"
            "\t200000\t700000\t701000\t1000\t1020\t9"
            "\t0\t1\t2\t3\t4\t5\t-2\t1",
            f"{prefix}\tPOST_END\t1",
        ))
    else:
        rows.extend((f"{prefix}\tPOST_BEGIN\t0", f"{prefix}\tPOST_END\t0"))
    rows.extend((
        f"{prefix}\tPROTECTED_START\t7\t515f41\t7ef8\t7ff8",
        f"{prefix}\tPROTECTED_CLEAR\t7\t515f5a\t7f00\t8000",
    ))
    return ("\n".join(rows) + "\n").encode("ascii")


def test_startup_syscall_calibration_parser_accepts_zero_and_errno_rows() -> None:
    transcript = _startup_syscall_calibration_transcript()
    empty = PROBE._parse_startup_syscall_calibration_stderr(transcript)
    assert empty["_raw_transcript_sha256"] == PROBE.hashlib.sha256(
        transcript
    ).hexdigest()
    assert empty["pre_root_returning_syscall_count"] == 1
    assert empty["pre_root_rows"][0]["return_value"] == 3
    assert empty["root_to_protected_returning_syscall_count"] == 0
    assert empty["root_to_protected_rows"] == []
    assert empty["root"] == {
        "tid": 7,
        "rip": 0x406D70,
        "rsp": 0x7FFF,
        "ssp": 0x8000,
    }

    observed = PROBE._parse_startup_syscall_calibration_stderr(
        _startup_syscall_calibration_transcript(with_post_row=True)
    )
    assert observed["root_to_protected_returning_syscall_count"] == 1
    assert observed["root_to_protected_rows"] == [{
        "ordinal": 0,
        "instruction_pointer": 0x700022,
        "stack_pointer": 0x7EF0,
        "object_index": 0,
        "object_device_major": 0,
        "object_device_minor": 0x1F,
        "object_inode": 0xABC,
        "object_size": 0x200000,
        "map_start": 0x700000,
        "map_end": 0x701000,
        "map_file_offset": 0x1000,
        "instruction_file_offset": 0x1020,
        "syscall_number": 9,
        "arguments": [0, 1, 2, 3, 4, 5],
        "return_value": -2,
        "is_error": True,
    }]


def test_startup_parser_accepts_only_pre_root_rows_for_typed_collector() -> None:
    legacy = _startup_syscall_calibration_transcript(with_post_row=True)
    lines = legacy.rstrip(b"\n").split(b"\n")
    root_index = next(
        index for index, line in enumerate(lines) if b"\tROOT\t" in line
    )
    typed = b"\n".join(lines[:root_index + 1]) + b"\n"

    observed = PROBE._parse_startup_syscall_calibration_stderr(
        typed, allow_typed_collector=True,
    )

    assert observed["pre_root_returning_syscall_count"] == 1
    assert observed["root_to_protected_returning_syscall_count"] == 0
    assert observed["root_to_protected_rows"] == []
    assert "protected_start" not in observed
    with pytest.raises(RuntimeError, match="incomplete|row count"):
        PROBE._parse_startup_syscall_calibration_stderr(typed)
    with pytest.raises(RuntimeError, match="gained legacy markers"):
        PROBE._parse_startup_syscall_calibration_stderr(
            legacy, allow_typed_collector=True,
        )
    with pytest.raises(RuntimeError, match="selector"):
        PROBE._parse_startup_syscall_calibration_stderr(
            typed, allow_typed_collector=1,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "old,new,match",
    (
        (b"\t7\t406d70", b"\t07\t406d70", "canonical lowercase hex"),
        (b"\t406d70\t", b"\t406D70\t", "canonical lowercase hex"),
        (b"\tPROTECTED_START\t7\t", b"\tPROTECTED_START\t8\t", "crossed TIDs"),
        (b"\t8000\t1\n", b"\t8000\t2\n", "pre-root count differs"),
    ),
)
def test_startup_syscall_calibration_parser_rejects_noncanonical_or_unbound_rows(
    old: bytes, new: bytes, match: str,
) -> None:
    malformed = _startup_syscall_calibration_transcript().replace(old, new, 1)
    with pytest.raises(RuntimeError, match=match):
        PROBE._parse_startup_syscall_calibration_stderr(malformed)


@pytest.mark.parametrize("separator", (b"\r\n", b"\v", b"\f", b"\x1c"))
def test_startup_syscall_calibration_parser_rejects_non_lf_framing(
    separator: bytes,
) -> None:
    transcript = _startup_syscall_calibration_transcript()
    malformed = transcript.replace(b"\n", separator, 1)
    with pytest.raises(RuntimeError):
        PROBE._parse_startup_syscall_calibration_stderr(malformed)


def test_startup_parser_allows_transform_rows_only_with_history_lane() -> None:
    transcript = _startup_syscall_calibration_transcript()
    transform_row = (
        f"{PROBE._PRE_ROOT_TRANSFORM_INPUT_PREFIX}\tDIAGNOSTIC\n"
    ).encode("ascii")
    combined = transcript + transform_row

    parsed = PROBE._parse_startup_syscall_calibration_stderr(
        combined,
        allow_pre_root_history=True,
        allow_pre_root_transform=True,
    )

    assert parsed["pre_root_returning_syscall_count"] == 1
    with pytest.raises(RuntimeError, match="unrelated stderr"):
        PROBE._parse_startup_syscall_calibration_stderr(
            combined,
            allow_pre_root_history=True,
        )
    with pytest.raises(RuntimeError, match="requires history"):
        PROBE._parse_startup_syscall_calibration_stderr(
            transcript,
            allow_pre_root_transform=True,
        )


def test_transform_parent_helpers_pin_unavailable_and_shared_route_fallbacks() -> None:
    helpers = PROBE._TRANSFORM_CAPTURE_HELPERS_SOURCE

    assert "route_id == SIZE_MAX && count != 0U" in helpers
    assert "pre_root_transform_route_continues" in helpers
    assert "if (*observation_count != 0U)" in helpers
    assert "effect->kind <= PRE_ROOT_TRANSFORM_MEMORY_LOAD" in helpers
    assert "current_ssp_available == 1" in helpers


def _pre_root_history_transcript() -> bytes:
    prefix = PROBE._PRE_ROOT_HISTORY_PREFIX
    rows = [
        f"{prefix}\tBEGIN",
        f"{prefix}\tROW\t0\tbranch\t1\t1"
        "\t1000\t2000\t0\t0\t0"
        "\t1010\t2000\t4000\t1\t0\t1\t10\t1\t90",
        f"{prefix}\tROW\t1\tcounted_loop\t4\t2"
        "\t1010\t2000\t4000\t1\t0"
        "\t1020\t2000\t4000\t1\t3000\t0\td9360\t1\t90",
        f"{prefix}\tROW\t2\tcounted_loop\t2\t3"
        "\t1020\t2000\t4000\t1\t3000"
        "\t1030\t2000\t4000\t1\t3000\t0\td0798\t1\t90",
        f"{prefix}\tROW\t3\tcounted_cycle\t2\t8"
        "\t1030\t2000\t4000\t1\t3000"
        "\t1040\t2000\t4000\t1\t3000\t1\ta651\t1\t90",
        f"{prefix}\tROW\t4\troot\t4\t1"
        "\t1040\t2000\t4000\t1\t3000"
        "\t406570\t2000\t4000\t1\t3000\t0\t30\t1\t90",
        f"{prefix}\tEND\t5",
    ]
    return ("\n".join(rows) + "\n").encode("ascii")


def test_pre_root_history_parser_binds_counted_rows_and_register_chain() -> None:
    transcript = _pre_root_history_transcript()
    parsed = PROBE._parse_pre_root_history_capture_stderr(transcript)

    assert parsed["_raw_transcript_sha256"] == hashlib.sha256(
        transcript
    ).hexdigest()
    assert parsed["row_count"] == 5
    assert [row["stop_class"] for row in parsed["rows"]] == [
        "branch", "counted_loop", "counted_loop", "counted_cycle", "root",
    ]
    assert [row["repeat_count"] for row in parsed["rows"]] == [1, 2, 3, 8, 1]
    assert [row["trap_code"] for row in parsed["rows"]] == [1, 4, 2, 2, 4]
    assert parsed["rows"][1]["file_offset"] == 0xD9360
    assert parsed["rows"][2]["file_offset"] == 0xD0798


def _counted_evolution_transcript() -> bytes:
    prefix = PROBE._PRE_ROOT_COUNTED_EVOLUTION_PREFIX
    names = (
        "rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "rsp",
        "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15",
    )

    def state(r13: int) -> list[int]:
        values = {name: 0x10 + index for index, name in enumerate(names)}
        values.update({"rsp": 0x2000, "r13": r13})
        return [values[name] for name in names]

    def row(
        ordinal: int, kind: str, repeat: int, before_r13: int, after_r13: int,
    ) -> str:
        values = [
            *state(before_r13), 0x4000, 1,
            *state(after_r13), 0x4000, 1,
        ]
        return (
            f"{prefix}\tROW\t{ordinal}\t{kind}\t{repeat}\t"
            + "\t".join(f"{value:x}" for value in values)
        )

    lines = [
        f"{prefix}\tBEGIN",
        row(1, "counted_loop", 2, 0, 0x3000),
        row(2, "counted_loop", 3, 0x3000, 0x3000),
        row(3, "counted_cycle", 8, 0x3000, 0x3000),
        f"{prefix}\tEND\t3",
    ]
    return ("\n".join(lines) + "\n").encode("ascii")


def test_pre_root_history_parser_binds_full_counted_boundary_states() -> None:
    transcript = _pre_root_history_transcript() + _counted_evolution_transcript()

    parsed = PROBE._parse_pre_root_history_capture_stderr(
        transcript,
        counted_capture=True,
    )

    assert len(parsed["counted_rows"]) == 3
    assert parsed["counted_rows"][0]["before"]["rsp"] == 0x2000
    assert parsed["counted_rows"][0]["after"]["r13"] == 0x3000
    assert parsed["counted_rows"][2]["repeat_count"] == 8

    malformed = transcript.replace(
        b"\t1c\t3000\t1e\t1f\t4000\t1\n",
        b"\t1c\t3001\t1e\t1f\t4000\t1\n",
        1,
    )
    with pytest.raises(RuntimeError, match="differs from history"):
        PROBE._parse_pre_root_history_capture_stderr(
            malformed,
            counted_capture=True,
        )


@pytest.mark.parametrize(
    "old,new,match",
    (
        (b"counted_loop\t4\t2", b"counted_loop\t4\t1", "repeat count"),
        (b"root\t4\t1", b"root\t4\t2", "repeat count"),
        (b"counted_loop\t4\t2", b"counted_loop\t1\t2", "trap code"),
        (
            b"ROW\t1\tcounted_loop\t4\t2\t1010",
            b"ROW\t1\tcounted_loop\t4\t2\t1011",
            "discontinuous",
        ),
    ),
)
def test_pre_root_history_parser_rejects_hostile_count_or_chain(
    old: bytes, new: bytes, match: str,
) -> None:
    malformed = _pre_root_history_transcript().replace(old, new, 1)
    with pytest.raises(RuntimeError, match=match):
        PROBE._parse_pre_root_history_capture_stderr(malformed)


def _calibration_normalization_fixture(
        *, aslr_delta: int = 0,
) -> tuple[dict[str, Any], Any, Any, Any]:
    plan = _phase1d5_policy_plan()
    plan.target_entry_rip = 0x515F41
    plan.root_return_rip = 0x515F5A
    plan.launcher_sha256 = "1" * 64
    plan.plan_sha256 = "2" * 64
    held_objects = tuple(
        SimpleNamespace(
            object_index=index,
            canonical_path=planned.canonical_path,
            sha256=planned.sha256,
            size=planned.size,
            device=f"00:{0x1f + index:02x}",
            inode=0xABC + index,
        )
        for index, planned in enumerate(plan.live_object_policy.manifest.objects)
    )
    seal = SimpleNamespace(
        held_objects=held_objects,
        load_biases=((0, 0),),
        digest=lambda: "3" * 64,
    )
    tid = 7 + aslr_delta
    root = {
        "tid": tid,
        "rip": plan.ordered_startup_policy.root_entry_rip,
        "rsp": 0x7FFF + aslr_delta,
        "ssp": 0x8000 + aslr_delta,
    }
    protected = {
        "tid": tid,
        "rip": plan.target_entry_rip,
        "rsp": 0x7EF8 + aslr_delta,
        "ssp": 0x7FF8 + aslr_delta,
    }
    clear = {
        "tid": tid,
        "rip": plan.root_return_rip,
        "rsp": 0x7F00 + aslr_delta,
        "ssp": 0x8000 + aslr_delta,
    }
    segment = plan.live_object_policy.manifest.objects[0].executable_segments[0]
    map_start = 0x700000 + aslr_delta
    instruction_file_offset = segment.file_offset + 10
    instruction_pointer = map_start + 12
    raw = {
        "_raw_transcript_sha256": f"{4 + aslr_delta:x}" * 64,
        "pre_root_returning_syscall_count": 1,
        "pre_root_rows": [{
            "ordinal": 0,
            "instruction_pointer": instruction_pointer,
            "stack_pointer": 0x7F00 + aslr_delta,
            "object_index": 0,
            "object_device_major": 0,
            "object_device_minor": 0x1F,
            "object_inode": 0xABC,
            "object_size": held_objects[0].size,
            "map_start": map_start,
            "map_end": map_start + 0x1000,
            "map_file_offset": segment.file_offset,
            "instruction_file_offset": instruction_file_offset,
            "syscall_number": 9,
            "arguments": [0, 1, 2, 3, 4, 5],
            "return_value": 3,
            "is_error": False,
        }],
        "root": root,
        "root_to_protected_returning_syscall_count": 0,
        "root_to_protected_rows": [],
        "protected_start": protected,
        "protected_clear": clear,
    }
    transport = SimpleNamespace(
        decoder_root_anchor=SimpleNamespace(**root),
        decoder_root_object_seal=seal,
        trusted_entry_transition=SimpleNamespace(
            tid=tid,
            rip_after=protected["rip"],
            rsp_after=protected["rsp"],
            ssp_after=protected["ssp"],
        ),
        final_candidate_stop=SimpleNamespace(**clear),
        supervisor_credentials=SimpleNamespace(seccomp_mode=2, seccomp_filters=1),
        candidate_credentials=SimpleNamespace(seccomp_mode=2, seccomp_filters=2),
    )
    return raw, plan, seal, transport


def test_calibration_normalization_uses_stop_file_offset_not_endpoint_maps() -> None:
    raw, plan, seal, transport = _calibration_normalization_fixture()
    seal.maps = ()

    result = PROBE._normalize_startup_syscall_calibration(
        raw, plan=plan, object_seal=seal, transport_result=transport
    )

    segment = plan.live_object_policy.manifest.objects[0].executable_segments[0]
    row = result["pre_root_normalized_rows"][0]
    assert row["syscall_instruction_file_offset"] == segment.file_offset + 10
    assert row["syscall_instruction_virtual_address"] == (
        segment.virtual_address + 10
    )
    assert result["pre_root_normalized_syscall_sites_bound"] is True
    assert result["root_to_protected_zero_syscall_observed"] is True
    assert result["root_to_protected_zero_syscall_phase_bound"] is False
    assert result["current_run_pre_root_policy_match_bound"] is False
    assert result["expected_pre_root_policy_loaded"] is False
    assert result["verifier_authority"] is False


def test_current_run_calibration_publishes_match_without_provenance(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    from strict_c_pipeline.src.verification import (
        forward_edge_live_transport as live_transport,
        forward_edge_zero_syscall_session as zero_session,
    )

    raw, plan, seal, transport = _calibration_normalization_fixture()

    class Inputs:
        pre_root_policy_sha256 = "5" * 64
        pre_root_policy_match_sha256 = "6" * 64
        calibration_zero_observation_sha256 = "7" * 64

    class Contract:
        plan_sha256 = plan.plan_sha256
        pre_root_policy_sha256 = Inputs.pre_root_policy_sha256
        pre_root_policy_match_sha256 = Inputs.pre_root_policy_match_sha256
        calibration_zero_observation_sha256 = (
            Inputs.calibration_zero_observation_sha256
        )
        runtime_object_seal_sha256 = seal.digest()
        root_to_protected_zero_syscall_phase_bound = True
        non_authoritative = True
        live_collector_provenance_bound = False
        verifier_authority = False
        rollout_authority = False

        def canonical_payload(self) -> dict[str, object]:
            return {"contract": "validated"}

    monkeypatch.setattr(live_transport, "ZeroSyscallSessionInputs", Inputs)
    monkeypatch.setattr(zero_session, "ZeroSyscallSessionContract", Contract)
    transport.zero_syscall_session_inputs = Inputs()
    transport.zero_syscall_session_contract = Contract()

    result = PROBE._normalize_startup_syscall_calibration(
        raw, plan=plan, object_seal=seal, transport_result=transport
    )

    assert result["root_to_protected_zero_syscall_phase_bound"] is True
    assert result["current_run_pre_root_policy_match_bound"] is True
    assert result["expected_pre_root_policy_loaded"] is True
    assert result["matches_expected_pre_root_policy"] is True
    assert result["complete_decoder_graph"] is True
    assert result["live_collector_provenance_bound"] is False
    assert result["verifier_authority"] is False
    assert result["rollout_authority"] is False


def test_calibration_normalization_is_aslr_stable_but_run_bound() -> None:
    first = _calibration_normalization_fixture()
    second = _calibration_normalization_fixture(aslr_delta=1)
    left = PROBE._normalize_startup_syscall_calibration(
        first[0], plan=first[1], object_seal=first[2],
        transport_result=first[3],
    )
    right = PROBE._normalize_startup_syscall_calibration(
        second[0], plan=second[1], object_seal=second[2],
        transport_result=second[3],
    )

    assert left["pre_root_normalized_rows"] == right["pre_root_normalized_rows"]
    assert left["pre_root_normalized_sequence_sha256"] == (
        right["pre_root_normalized_sequence_sha256"]
    )
    assert left["raw_transcript_sha256"] != right["raw_transcript_sha256"]
    assert left["phase_contract_sha256"] != right["phase_contract_sha256"]


@pytest.mark.parametrize(
    "field,value,match",
    (
        ("object_inode", 0xABD, "held object"),
        ("instruction_file_offset", 0, "file offset"),
    ),
)
def test_calibration_normalization_rejects_stop_identity_or_offset_tamper(
        field: str, value: int, match: str,
) -> None:
    raw, plan, seal, transport = _calibration_normalization_fixture()
    raw["pre_root_rows"][0][field] = value

    with pytest.raises(RuntimeError, match=match):
        PROBE._normalize_startup_syscall_calibration(
            raw, plan=plan, object_seal=seal, transport_result=transport
        )


def test_calibration_normalization_rejects_pf_x_padding() -> None:
    raw, plan, seal, transport = _calibration_normalization_fixture()
    segment = plan.live_object_policy.manifest.objects[0].executable_segments[0]
    row = raw["pre_root_rows"][0]
    row["instruction_file_offset"] = segment.file_offset + segment.file_size
    row["map_file_offset"] = row["instruction_file_offset"] - 10

    with pytest.raises(RuntimeError, match="PF_X file span"):
        PROBE._normalize_startup_syscall_calibration(
            raw, plan=plan, object_seal=seal, transport_result=transport
        )


def test_bounded_pipe_drain_returns_exact_bytes_and_rejects_overflow() -> None:
    read_fd, write_fd = os.pipe()
    with os.fdopen(read_fd, "rb", closefd=True) as stream:
        drain = PROBE._BoundedPipeDrain(stream, cap=8)
        drain.start()
        os.write(write_fd, b"evidence")
        os.close(write_fd)
        assert drain.finish(time.monotonic() + 1.0) == b"evidence"

    read_fd, write_fd = os.pipe()
    with os.fdopen(read_fd, "rb", closefd=True) as stream:
        drain = PROBE._BoundedPipeDrain(stream, cap=8)
        drain.start()
        os.write(write_fd, b"head-middle-tail")
        os.close(write_fd)
        with pytest.raises(
            PROBE._BoundedPipeDrainOverflow,
            match="exceeded calibration cap",
        ) as raised:
            drain.finish(time.monotonic() + 1.0)
        assert raised.value.stderr == b"hee-tail"

    read_fd, write_fd = os.pipe()
    with os.fdopen(read_fd, "rb", closefd=True) as stream:
        drain = PROBE._BoundedPipeDrain(stream, cap=1)
        drain.start()
        os.write(write_fd, b"xy")
        os.close(write_fd)
        with pytest.raises(PROBE._BoundedPipeDrainOverflow) as raised:
            drain.finish(time.monotonic() + 1.0)
        assert raised.value.stderr == b"x"

    read_fd, write_fd = os.pipe()
    with os.fdopen(read_fd, "rb", closefd=True) as stream:
        drain = PROBE._BoundedPipeDrain(stream, cap=8)
        drain.start()
        os.write(write_fd, b"done")
        os.close(write_fd)
        deadline = time.monotonic() - 1.0
        for _ in range(100):
            if not drain._thread.is_alive():
                break
            time.sleep(0.001)
        assert drain.finish(deadline) == b"done"


def test_bounded_pipe_drain_drops_only_canonical_sampled_asan_success() -> None:
    progress = (
        b"asan_write_protocol=progress resumes=1024 rip=4d07f6 "
        b"active=counted_loop\n"
    )
    breakpoint = (
        b"asan_write_protocol=brkpt_stop start=4d07d0 end=4d07f6 "
        b"after=4d07f6 mode=counted_loop resumes=1024 dr6=4000 errno=0\n"
    )
    read_fd, write_fd = os.pipe()
    with os.fdopen(read_fd, "rb", closefd=True) as stream:
        drain = PROBE._BoundedPipeDrain(
            stream,
            cap=9,
            drop_sampled_asan_success_telemetry=True,
        )
        drain.start()
        os.write(write_fd, progress[:17])
        os.write(write_fd, progress[17:] + b"evidence\n" + breakpoint)
        os.close(write_fd)
        assert drain.finish(time.monotonic() + 1.0) == b"evidence\n"

    for diagnostic in (
        b"asan_write_protocol=progress resumes=no rip=4d07f6 "
        b"active=counted_loop\n",
        b"asan_write_protocol=exchange_failed rip=4d07d0 errno=71\n",
    ):
        read_fd, write_fd = os.pipe()
        with os.fdopen(read_fd, "rb", closefd=True) as stream:
            drain = PROBE._BoundedPipeDrain(
                stream,
                cap=8,
                drop_sampled_asan_success_telemetry=True,
            )
            drain.start()
            os.write(write_fd, diagnostic)
            os.close(write_fd)
            with pytest.raises(PROBE._BoundedPipeDrainOverflow):
                drain.finish(time.monotonic() + 1.0)


def test_held_error_stderr_retains_decisive_tail() -> None:
    stderr = b"header:" + (b"x" * 2400) + b":decisive-tail"
    rendered = PROBE._held_error_stderr(stderr)
    assert rendered.startswith("header:")
    assert "...<bounded middle omitted>..." in rendered
    assert rendered.endswith(":decisive-tail")
    assert len(rendered) < len(stderr)


def test_held_error_stderr_preserves_short_diagnostic() -> None:
    assert PROBE._held_error_stderr(b"short diagnostic\n") == "short diagnostic"


def test_unconfined_seccomp_exception_is_scoped_to_held_calibration() -> None:
    source = SCRIPT.read_text(encoding="utf-8")
    ordinary = source.split("def run_probe(", 1)[1].split(
        "def run_held_trace(", 1
    )[0]
    held = source.split("def run_held_trace(", 1)[1]

    assert "seccomp=unconfined" not in ordinary
    assert held.count('("--security-opt=seccomp=unconfined",)') == 1
    assert "if startup_syscall_calibration" in held


def test_held_cancellation_outranks_wait_cleanup_and_drain_failures() -> None:
    cancellation = KeyboardInterrupt("cancel during wait")
    with pytest.raises(KeyboardInterrupt) as raised:
        PROBE._raise_held_cancellation(
            context_error=RuntimeError("cleanup failed"),
            lifecycle_error=cancellation,
            protocol_error=RuntimeError("protocol failed"),
            drain_error=RuntimeError("drain failed"),
        )
    assert raised.value is cancellation
    assert any("protocol also failed" in note for note in cancellation.__notes__)
    assert any("context cleanup also failed" in note for note in cancellation.__notes__)
    assert any("stderr drain also failed" in note for note in cancellation.__notes__)

    drain_cancellation = SystemExit(9)
    with pytest.raises(SystemExit) as raised:
        PROBE._raise_held_cancellation(
            context_error=RuntimeError("cleanup failed"),
            lifecycle_error=None,
            protocol_error=RuntimeError("protocol failed"),
            drain_error=drain_cancellation,
        )
    assert raised.value is drain_cancellation
    assert any("protocol also failed" in note for note in drain_cancellation.__notes__)


def test_v5d8d_report_boundary_replays_main_to_caller_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Stop(NamedTuple):
        tid: int
        rip: int
        rsp: int
        ssp: int

    class Transition(NamedTuple):
        ordinal: int
        before: Stop
        after: Stop
        block_start_rip: int
        block_end_rip: int
        terminator: str
        source_block_sha256: str
        ticket_sha256: str

    class Snapshot:
        decoder_seal_sha256 = "1" * 64
        ordered_startup_policy_sha256 = "2" * 64
        snapshot_pid = 73
        snapshot_sha256 = "3" * 64
        live_collector_provenance_bound = False
        gap_free_history = False
        confinement_complete = False
        verifier_authority = False
        rollout_authority = False

        def canonical_bytes(self, _deadline: float) -> bytes:
            return b"{}"

    before = Stop(73, 0x406570, 0x9007, 0xA000)
    root_after = Stop(73, 0x7002A200, 0x8FE8, 0x9FF8)
    main_after = Stop(73, 0x406000, 0x8F00, 0x9F00)
    caller_after = Stop(73, 0x406020, 0x8EE0, 0x9F00)
    root_transition = Transition(
        0,
        before,
        root_after,
        0x406570,
        0x406595,
        "call_indirect",
        "4" * 64,
        "5" * 64,
    )
    libc_transition = Transition(
        1,
        root_after,
        main_after,
        0x7002A200,
        0x7002A240,
        "call_indirect",
        "7" * 64,
        "8" * 64,
    )
    main_transition = Transition(
        2,
        main_after,
        caller_after,
        0x406000,
        0x406020,
        "conditional",
        "9" * 64,
        "a" * 64,
    )
    transitions = (root_transition, libc_transition, main_transition)
    transcript_sha256 = "6" * 64

    class Replay:
        def __init__(self) -> None:
            self.transcript_sha256 = transcript_sha256
            self.current_stop = before
            self.index = 0

        def prepare_resume(self, raw: bytes, read_word: Any) -> object:
            assert raw == (b"root", b"libc", b"main")[self.index]
            return self.index

        def complete_stop(
            self, _ticket: object, observed: Stop, read_word: Any
        ) -> Transition:
            expected = transitions[self.index]
            assert observed == expected.after
            assert read_word(self.index + 1) == 0x406595 + self.index
            self.current_stop = observed
            self.index += 1
            return expected

    monkeypatch.setattr(
        collector_session,
        "CollectorSessionSnapshot",
        Snapshot,
    )
    monkeypatch.setattr(collector_trace, "CollectorStopState", Stop)
    monkeypatch.setattr(collector_trace, "CollectorTransition", Transition)
    monkeypatch.setattr(
        collector_trace,
        "begin_collector_trace",
        lambda snapshot, initial: (
            Replay()
            if type(snapshot) is Snapshot and initial == before
            else pytest.fail("collector replay inputs differ")
        ),
    )
    arguments = {
        "decoder_policy": SimpleNamespace(complete_decoder_graph=True),
        "decoder_seal": SimpleNamespace(seal_sha256="1" * 64),
        "ordered_startup_policy": SimpleNamespace(
            policy_sha256="2" * 64,
            root_block_bytes=b"root",
            root_return_rip=0x406595,
        ),
        "decoder_root_anchor": SimpleNamespace(
            tid=before.tid,
            rip=before.rip,
            rsp=before.rsp,
            ssp=before.ssp,
        ),
        "startup_transition": SimpleNamespace(
            tid=root_after.tid,
            rip_after=root_after.rip,
            rsp_after=root_after.rsp,
            ssp_after=root_after.ssp,
        ),
        "main_entry_anchor": SimpleNamespace(
            tid=main_after.tid,
            rip=main_after.rip,
            rsp=main_after.rsp,
            ssp=main_after.ssp,
        ),
        "outer_call_transition": SimpleNamespace(
            tid=caller_after.tid,
            rip_before=caller_after.rip,
            rsp_before=caller_after.rsp,
            ssp_before=caller_after.ssp,
        ),
        "collector_snapshot": Snapshot(),
        "collector_root_transition": root_transition,
        "collector_startup_transitions": transitions,
        "collector_replay_evidence": (
            CollectorStepReplayEvidence(
                b"root", ((1, 0x406595),)
            ),
            CollectorStepReplayEvidence(
                b"libc", ((2, 0x406596),)
            ),
            CollectorStepReplayEvidence(
                b"main", ((3, 0x406597),)
            ),
        ),
        "collector_transcript_sha256": transcript_sha256,
        "collector_max_steps": 3,
        "deadline_monotonic": PROBE.time.monotonic() + 1.0,
    }

    result = PROBE._validated_collector_startup_evidence(**arguments)

    assert result["collector_snapshot_sha256"] == "3" * 64
    assert result["collector_transcript_sha256"] == transcript_sha256
    assert result["collector_root_transition"]["before"] == list(before)
    assert result["startup_singleblock_count"] == 3
    assert result["collector_max_steps"] == 3
    assert result["root_singleblock_count"] == 1
    assert result["main_to_caller_singleblock_count"] == 1
    assert result["main_to_caller_ticketed"] is True
    assert result["live_collector_provenance_bound"] is False

    with pytest.raises(RuntimeError, match="differs from live anchors"):
        PROBE._validated_collector_startup_evidence(
            **{**arguments, "collector_transcript_sha256": "7" * 64}
        )
    with pytest.raises(RuntimeError, match="differs from live anchors"):
        PROBE._validated_collector_startup_evidence(
            **{
                **arguments,
                "outer_call_transition": SimpleNamespace(
                    tid=caller_after.tid,
                    rip_before=caller_after.rip + 1,
                    rsp_before=caller_after.rsp,
                    ssp_before=caller_after.ssp,
                ),
            }
        )
    with pytest.raises(RuntimeError, match="unexpected collector evidence"):
        PROBE._validated_collector_startup_evidence(
            **{
                **arguments,
                "decoder_policy": SimpleNamespace(
                    complete_decoder_graph=False
                ),
            }
        )
    with pytest.raises(RuntimeError, match="inputs and contract differ"):
        PROBE._validated_collector_startup_evidence(
            **{
                **arguments,
                "zero_syscall_session_contract": object(),
            }
        )
    with pytest.raises(RuntimeError, match="live inputs are malformed"):
        PROBE._validated_collector_startup_evidence(
            **{
                **arguments,
                "plan_sha256": "b" * 64,
                "trusted_entry_transition": object(),
                "zero_syscall_session_contract": object(),
                "zero_syscall_session_inputs": object(),
                "zero_syscall_parent_pid": 1,
                "zero_syscall_parent_start_time_ticks": 2,
            }
        )


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc unavailable")
def test_waitable_tracee_drain_reaches_echild_and_times_out_live_child(
    tmp_path: Path,
) -> None:
    source_path = tmp_path / "held_parent.c"
    harness_path = tmp_path / "drain_harness.c"
    binary_path = tmp_path / "drain_harness"
    source_path.write_text(PROBE.HELD_PARENT_SOURCE, encoding="utf-8")
    harness_path.write_text(
        r'''
#define main held_parent_program_main
#include "held_parent.c"
#undef main

int main(void) {
    pid_t traced;
    pid_t live;
    int status = 0;
    uint64_t started;

    if (drain_waitable_tracees(
            monotonic_ns() + UINT64_C(100000000)) != 0) {
        return 10;
    }
    traced = fork();
    if (traced < 0) {
        return 11;
    }
    if (traced == 0) {
        if (prctl(PR_SET_PDEATHSIG, SIGKILL) != 0 || getppid() == 1
                || ptrace(PTRACE_TRACEME, 0, NULL, NULL) != 0
                || raise(SIGSTOP) != 0) {
            _exit(91);
        }
        for (;;) {
            (void)pause();
        }
    }
    if (drain_waitable_tracees(
            monotonic_ns() + UINT64_C(1000000000)) != 0) {
        return 12;
    }
    errno = 0;
    if (waitpid(traced, &status, __WALL | WNOHANG) != -1
            || errno != ECHILD) {
        return 13;
    }

    live = fork();
    if (live < 0) {
        return 14;
    }
    if (live == 0) {
        if (prctl(PR_SET_PDEATHSIG, SIGKILL) != 0 || getppid() == 1) {
            _exit(92);
        }
        for (;;) {
            (void)pause();
        }
    }
    started = monotonic_ns();
    errno = 0;
    if (drain_waitable_tracees(
            started + UINT64_C(20000000)) != -1
            || errno != ETIMEDOUT
            || monotonic_ns() - started > UINT64_C(500000000)) {
        (void)kill(live, SIGKILL);
        (void)waitpid(live, &status, 0);
        return 15;
    }
    if (kill(live, SIGKILL) != 0 || waitpid(live, &status, 0) != live
            || !WIFSIGNALED(status) || WTERMSIG(status) != SIGKILL) {
        return 16;
    }
    return 0;
}
''',
        encoding="utf-8",
    )
    compile_result = subprocess.run(
        [
            "gcc", "-std=c11", "-Wall", "-Wextra", "-Werror",
            "-pedantic", "-O2", str(harness_path), "-o", str(binary_path),
        ],
        text=True,
        capture_output=True,
        check=False,
        timeout=10.0,
    )
    assert compile_result.returncode == 0, compile_result.stderr
    assert compile_result.stdout == ""
    assert compile_result.stderr == ""

    run_result = subprocess.run(
        [str(binary_path)],
        text=True,
        capture_output=True,
        check=False,
        timeout=5.0,
    )
    assert run_result.returncode == 0, run_result.stderr
    assert run_result.stdout == ""
    assert run_result.stderr == ""


@pytest.mark.parametrize("cc, timeout", (("", 1.0), ("gcc", True), ("gcc", 0.9)))
def test_held_configuration_fails_before_docker(cc: Any, timeout: Any) -> None:
    with pytest.raises(ValueError):
        PROBE._validate_held_config(cc, timeout)


def test_run_held_trace_allows_full_asan_writer_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Captured(RuntimeError):
        pass

    def capture(
        cc: str, timeout: float, *, maximum_timeout: float
    ) -> None:
        assert cc == "gcc"
        assert timeout == 10800.0
        assert maximum_timeout == 10800.0
        raise Captured

    monkeypatch.setattr(PROBE, "_validate_held_config", capture)
    with pytest.raises(Captured):
        PROBE.run_held_trace(
            object(),
            timeout=10800.0,
            asan_writer_monitor_plan=object(),
        )


def test_run_held_trace_rejects_non_plan_before_docker(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise AssertionError("Docker must not run for a non-plan")

    monkeypatch.setattr(PROBE, "_resolve_local_docker_authority", forbidden)
    with pytest.raises(ValueError, match="LiveParentPlan"):
        PROBE.run_held_trace(object(), timeout=1.0)


@pytest.mark.skipif(
    os.environ.get("C_MODELS_RUN_DOCKER_PROBES") != "1",
    reason="set C_MODELS_RUN_DOCKER_PROBES=1 for live immutable-Docker probe",
)
def test_live_immutable_docker_duplex_probe() -> None:
    result = PROBE.run_probe(rounds=4, payload_bytes=32, timeout=15.0)

    assert result["supported"] is True
    assert result["non_authoritative"] is True
    assert result["execution_lane"] == "immutable_container"
    assert result["container_image"].startswith("sha256:")
    assert result["compiler"].startswith("gcc 13.")
    assert result["compiler_target"] == "x86_64-linux-gnu"
    assert result["docker_authority"]["local"] is True
    assert result["docker_authority"]["context"] == "default"
    assert result["docker_authority"]["endpoint"].startswith("unix://")
    assert result["rounds"] == 4
    assert result["maximum_wall_seconds"] == (
        result["work_timeout_seconds"] + result["cleanup_reserve_seconds"]
    )
    assert result["elapsed_seconds"] <= result["maximum_wall_seconds"]
    assert len(result["rtt_samples_ns"]) == result["rounds"]
    assert result["runtime_evidence"]["sha256"] == result["executable_sha256"]
    assert result["kernel"] == result["runtime_evidence"]["kernel"]
    assert result["machine"] == "x86_64"
    assert len(result["parent_sha256"]) == 64
    assert result["runtime_evidence"]["mount_dev"] > 0
    assert result["runtime_evidence"]["mount_ino"] > 0
    assert (result["runtime_evidence"]["mount_dev"]
            == result["runtime_evidence"]["exe_dev"])
    assert (result["runtime_evidence"]["mount_ino"]
            == result["runtime_evidence"]["exe_ino"])
    assert 1 <= result["runtime_evidence"]["map_rows"] <= 4096
    assert (1 <= result["runtime_evidence"]["executable_map_rows"]
            <= result["runtime_evidence"]["map_rows"])
    assert result["runtime_evidence"]["writable_executable_map_rows"] == 0
    assert result["runtime_evidence"]["ptrace_exec_stop"] == 1
    assert result["runtime_evidence"]["protocol_fds_isolated"] == 1
    assert result["runtime_evidence"]["task_count"] == 1
    assert result["runtime_evidence"]["fd_count"] == 3
    assert result["runtime_evidence"]["parent_pid1"] == 1
    assert result["cleanup_evidence"]["tracee_reaped"] == 1
    assert result["cleanup_evidence"]["proc_absent"] == 1
    assert result["cleanup_evidence"]["pidfd_kill_used"] == 1
    assert result["rtt_p50_ns"] > 0
    assert result["rtt_p95_ns"] >= result["rtt_p50_ns"]
    assert result["container_removed"] is True


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc unavailable")
def test_asan_write_protocol_reserves_terminal_drain_at_runtime(
        tmp_path: Path,
) -> None:
    source = PROBE._ASAN_WRITE_PROTOCOL_PARENT_SOURCE
    helper = source[
        source.index("#define ASAN_WRITE_PROTOCOL_TERMINAL_DRAIN_NS"):
        source.index("\nstruct asan_write_protocol_state")
    ]
    program = f"""
#include <stddef.h>
#include <stdint.h>

struct wire_state {{
    uint64_t deadline_ns;
}};

{helper}

int main(void) {{
    struct wire_state wire = {{UINT64_C(6000000000)}};
    if (asan_write_protocol_trace_deadline(&wire) != UINT64_C(1000000000)) {{
        return 1;
    }}
    wire.deadline_ns = UINT64_C(5000000000);
    if (asan_write_protocol_trace_deadline(&wire) != 0U) {{
        return 2;
    }}
    if (asan_write_protocol_trace_deadline(NULL) != 0U) {{
        return 3;
    }}
    return 0;
}}
"""
    executable = tmp_path / "terminal-drain"
    compiled = subprocess.run(
        [
            "gcc", "-x", "c", "-std=c11", "-Wall", "-Wextra",
            "-Werror", "-pedantic", "-O2", "-o", str(executable), "-",
        ],
        input=program,
        text=True,
        capture_output=True,
        check=False,
        timeout=10.0,
    )
    assert compiled.returncode == 0, compiled.stderr
    run = subprocess.run(
        [str(executable)],
        capture_output=True,
        check=False,
        timeout=5.0,
    )
    assert run.returncode == 0
    assert run.stdout == b""
    assert run.stderr == b""


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc unavailable")
def test_observed_loader_cycle_c_owner_accepts_cycle_or_pinned_exit(
    tmp_path: Path,
) -> None:
    source = PROBE._ASAN_WRITE_PROTOCOL_PARENT_SOURCE
    helper = source[
        source.index("static int asan_write_protocol_observe_loader_cycle("):
        source.index("\nstatic int asan_write_protocol_object_index(")
    ]
    program = rf"""
#include <errno.h>
#include <inttypes.h>
#include <signal.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

typedef int pid_t;
typedef struct {{ int si_code; }} siginfo_t;
struct user_regs_struct {{
    unsigned long long rip;
    unsigned long long rsp;
    unsigned long long r13;
}};

#define PTRACE_SINGLEBLOCK 1
#define PTRACE_GETSIGINFO 2
#define PTRACE_GETREGS 3

static unsigned long long mock_bias = UINT64_C(0x700000000000);
static size_t mock_step;
static int mock_diverge;
static int mock_exit;
static const uint64_t mock_offsets[] = {{
    UINT64_C(0xa590), UINT64_C(0xa5c2),
    UINT64_C(0xa639), UINT64_C(0xa651)
}};

static long ptrace(int request, pid_t child, void *address, void *data) {{
    (void)child;
    (void)address;
    if (request == PTRACE_SINGLEBLOCK) {{
        ++mock_step;
        return 0;
    }}
    if (request == PTRACE_GETSIGINFO) {{
        ((siginfo_t *)data)->si_code = 4;
        return 0;
    }}
    if (request == PTRACE_GETREGS && mock_step >= 1U && mock_step <= 4U) {{
        struct user_regs_struct *row = data;
        row->rip = mock_bias + mock_offsets[mock_step - 1U];
        if (mock_exit && mock_step == 3U) {{
            row->rip = mock_bias + (mock_exit == 1
                ? UINT64_C(0xa818) : UINT64_C(0xa9b5));
        }}
        if (mock_diverge && mock_step == 2U) {{
            ++row->rip;
        }}
        row->rsp = UINT64_C(0x7ffeff00);
        row->r13 = UINT64_C(0x710000);
        return 0;
    }}
    return -1;
}}

static int wait_exact_asan_write_stop(
        pid_t child, int request, uint64_t deadline_ns) {{
    (void)child;
    (void)request;
    (void)deadline_ns;
    return 0;
}}
static int require_credential_boundary(pid_t child, unsigned int filters) {{
    (void)child;
    (void)filters;
    return 0;
}}
static int require_single_root_task(pid_t child) {{
    (void)child;
    return 0;
}}
static int read_optional_asan_write_ssp(
        pid_t child, unsigned long *ssp, int *available) {{
    (void)child;
    *ssp = 0UL;
    *available = 0;
    return 0;
}}
static int read_debug_register(
        pid_t child, unsigned int ordinal, unsigned long *value) {{
    (void)child;
    (void)ordinal;
    *value = 1UL << 14U;
    return 0;
}}
static int write_debug_register(
        pid_t child, unsigned int ordinal, unsigned long value) {{
    (void)child;
    (void)ordinal;
    (void)value;
    return 0;
}}

{helper}

int main(void) {{
    struct user_regs_struct before = {{
        mock_bias + UINT64_C(0xa651),
        UINT64_C(0x7ffeff00), UINT64_C(0x710000)
    }};
    struct user_regs_struct after = {{0U, 0U, 0U}};
    siginfo_t information = {{0}};
    unsigned long debug_status = 0UL;
    if (asan_write_protocol_observe_loader_cycle(
            7, UINT64_C(1000), 3U, mock_bias, &before,
            &after, &information, &debug_status) != 0
            || mock_step != 4U
            || after.rip != before.rip
            || debug_status != 0UL) {{
        return 1;
    }}
    mock_step = 0U;
    mock_diverge = 1;
    if (asan_write_protocol_observe_loader_cycle(
            7, UINT64_C(1000), 3U, mock_bias, &before,
            &after, &information, &debug_status) == 0
            || mock_step != 2U) {{
        return 2;
    }}
    mock_step = 0U;
    mock_diverge = 0;
    mock_exit = 1;
    if (asan_write_protocol_observe_loader_cycle(
            7, UINT64_C(1000), 3U, mock_bias, &before,
            &after, &information, &debug_status) != 0
            || mock_step != 3U
            || after.rip != mock_bias + UINT64_C(0xa818)
            || debug_status != 0UL) {{
        return 3;
    }}
    mock_step = 0U;
    mock_exit = 2;
    if (asan_write_protocol_observe_loader_cycle(
            7, UINT64_C(1000), 3U, mock_bias, &before,
            &after, &information, &debug_status) != 0
            || mock_step != 3U
            || after.rip != mock_bias + UINT64_C(0xa9b5)
            || debug_status != 0UL) {{
        return 4;
    }}
    return 0;
}}
"""
    binary = tmp_path / "observed-loader-cycle-owner"
    compiled = subprocess.run(
        [
            "gcc", "-x", "c", "-std=c11", "-Wall", "-Wextra",
            "-Werror", "-pedantic", "-O2", "-o", str(binary), "-",
        ],
        input=program,
        text=True,
        capture_output=True,
        check=False,
        timeout=10.0,
    )
    assert compiled.returncode == 0, compiled.stderr
    executed = subprocess.run(
        [str(binary)], capture_output=True, text=True,
        check=False, timeout=10.0,
    )
    assert executed.returncode == 0, executed.stderr
