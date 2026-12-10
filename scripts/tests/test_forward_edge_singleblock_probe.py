"""Runtime contract for the default-off forward-edge capability probe."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import stat
import subprocess

import pytest


SCRIPT = Path(__file__).parents[1] / "audits" / "forward_edge_singleblock_probe.py"
SPEC = importlib.util.spec_from_file_location("forward_edge_singleblock_probe", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
PROBE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PROBE)


def test_singleblock_capability_probe_is_live_or_explicitly_unsupported() -> None:
    try:
        result = PROBE.run_probe(timeout=10.0)
    except PROBE.ProbeUnsupported as exc:
        pytest.skip(str(exc))

    assert result["backend"] == "linux-ptrace-singleblock-capability-x86_64-v1"
    assert result["supported"] is True
    assert result["tracee_exit"] == 0
    assert result["block_stops"] > 0
    assert result["requests"] >= result["block_stops"]
    assert sum(result["trap_codes"]) == result["block_stops"]
    assert result["exitkill_armed"] is True
    assert result["pdeathsig_armed"] is True
    assert result["kernel"]
    assert result["machine"] == "x86_64"
    assert result["saw_leaf"] is True
    assert result["saw_middle"] is True
    assert result["saw_after_syscall"] is True
    assert result["saw_signal_delivery"] is True


def test_singleblock_probe_has_bounded_failure_paths() -> None:
    source = PROBE.PROBE_SOURCE

    assert "PTRACE_SINGLEBLOCK" in source
    assert "PTRACE_O_EXITKILL" in source
    assert "PTRACE_SETOPTIONS" in source
    assert "PR_SET_PDEATHSIG" in source
    assert "waitpid_nointr" in source
    assert "kill_and_reap(child)" in source
    assert "uname(&system_name)" in source
    assert "MAX_STOPS 100000U" in source
    assert "information.si_code < TRAP_BRKPT" in source
    assert "information.si_code > TRAP_PERF" in source
    assert "kill(child, SIGKILL)" in source
    assert "WIFSIGNALED(status)" in source
    for flag in (
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
    ):
        assert flag in PROBE._DOCKER_ISOLATION_FLAGS


def test_traceme_denial_is_a_failure_not_an_unsupported_skip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fixed tracee exits22 on denied TRACEME; its parent returns24."""
    monkeypatch.setattr(PROBE.platform, "system", lambda: "Linux")
    monkeypatch.setattr(PROBE.platform, "machine", lambda: "x86_64")
    calls = []

    def run(args, **_kwargs):
        calls.append(args)
        return subprocess.CompletedProcess(args, 0 if len(calls) == 1 else 24, "", "")

    monkeypatch.setattr(PROBE.subprocess, "run", run)
    with pytest.raises(RuntimeError, match="capability probe failed with 24") as error:
        PROBE.run_probe(timeout=1.0)
    assert not isinstance(error.value, PROBE.ProbeUnsupported)
    assert len(calls) == 2


def test_singleblock_probe_runs_in_resolved_immutable_verifier_image() -> None:
    try:
        result = PROBE.run_probe(
            timeout=10.0,
            container_image=PROBE._DEFAULT_CONTAINER_IMAGE,
        )
    except (OSError, PROBE.ProbeUnsupported, TimeoutError) as exc:
        pytest.skip(str(exc))

    assert result["execution_lane"] == "immutable_container"
    assert result["container_image"].startswith("sha256:")
    assert len(result["container_image"]) == 71
    assert result["compiler"].startswith("gcc 13.")
    assert result["kernel"]
    assert result["machine"] == "x86_64"
    assert result["block_stops"] == sum(result["trap_codes"])
    assert result["exitkill_armed"] is True
    assert result["pdeathsig_armed"] is True


@pytest.mark.parametrize("mask", (0o022, 0o027, 0o077))
def test_container_compiler_can_read_fixed_source_under_private_umask(
    monkeypatch: pytest.MonkeyPatch, mask: int,
) -> None:
    class CompilerReached(RuntimeError):
        pass

    monkeypatch.setattr(PROBE.platform, "system", lambda: "Linux")
    monkeypatch.setattr(PROBE.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(PROBE, "_resolve_container_image", lambda *_: "sha256:" + "a" * 64)

    def compiler_boundary(args, *, name, timeout):
        assert args[args.index("-u") + 1] == "65534:65534"
        if name.startswith("cmodels_cfi_version_"):
            return subprocess.CompletedProcess(args, 0, "13.3.0\n", "")
        assert name.startswith("cmodels_cfi_compile_")
        mount = args[args.index("-v") + 1]
        source = Path(mount.removesuffix(":/src:rw")) / "probe.c"
        assert source.read_text(encoding="utf-8") == PROBE.PROBE_SOURCE
        mode = source.stat().st_mode
        assert not mode & (stat.S_IWGRP | stat.S_IWOTH)
        if not mode & stat.S_IROTH:
            return subprocess.CompletedProcess(args, 1, "", "probe.c: Permission denied")
        raise CompilerReached("non-owner compiler can read the fixed source")

    monkeypatch.setattr(PROBE, "_run_docker", compiler_boundary)
    previous = os.umask(mask)
    try:
        with pytest.raises(CompilerReached):
            PROBE.run_probe(container_image=PROBE._DEFAULT_CONTAINER_IMAGE)
    finally:
        os.umask(previous)


def test_initial_unexpected_stop_is_killed_and_reaped(tmp_path: Path) -> None:
    source = tmp_path / "probe.c"
    binary = tmp_path / "probe"
    source.write_text(
        PROBE.PROBE_SOURCE.replace("raise(SIGSTOP)", "raise(SIGTSTP)", 1),
        encoding="utf-8",
    )
    compiled = subprocess.run(
        [
            "gcc", "-std=c11", "-Wall", "-Wextra", "-Werror",
            "-pedantic", "-O2", "-no-pie", str(source), "-o", str(binary),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if compiled.returncode != 0:
        pytest.skip(compiled.stderr)

    result = subprocess.run(
        [str(binary)],
        capture_output=True,
        text=True,
        timeout=5.0,
        check=False,
    )
    live = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            if Path(os.readlink(entry / "exe")) == binary:
                live.append(int(entry.name))
        except (FileNotFoundError, PermissionError, OSError):
            continue

    assert result.returncode == 24
    assert live == []
