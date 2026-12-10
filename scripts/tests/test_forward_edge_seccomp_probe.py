"""Contracts for the non-authoritative TRACESECCOMP ordering probe."""

from __future__ import annotations

from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import pytest


SCRIPT = Path(__file__).parents[1] / "audits" / "forward_edge_seccomp_probe.py"
SPEC = importlib.util.spec_from_file_location("forward_edge_seccomp_probe", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
PROBE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PROBE)


def valid_payload() -> dict[str, object]:
    return {
        "schema_version": 1,
        "supported": True,
        "non_authoritative": True,
        "gap_free_history": False,
        "ptrace_options": PROBE.PTRACE_OPTIONS,
        "trace_tag": PROBE.TRACE_TAG,
        "singleblock_request": PROBE.PTRACE_SINGLEBLOCK_X86_64,
        "ready_traps": 1,
        "singleblock_resumes": 1,
        "audit_arch": PROBE.AUDIT_ARCH_X86_64,
        "syscall_number": PROBE.GETPID_SYSCALL_X86_64,
        "syscall_args": list(PROBE.SYSCALL_ARGS),
        "seccomp_events": 1,
        "syscall_exit_stops": 1,
        "seccomp_ip": 0x401005,
        "seccomp_sp": 0x7FFF0000,
        "exit_ip": 0x401005,
        "exit_sp": 0x7FFF0000,
        "tracee_pid": 73,
        "syscall_return": 73,
        "syscall_is_error": False,
        "tracee_exit": 0,
        "waits": 5,
        "reaped": True,
        "proc_absent": True,
        "live_tracees": 0,
        "exitkill_armed": True,
        "traceseccomp_armed": True,
        "tracesysgood_armed": True,
        "pdeathsig_armed": True,
        "sequence": (
            "ready_trap,singleblock_resume,seccomp_entry,"
            "syscall_exit,tracee_exit"
        ),
        "kernel": "6.17.0-35-generic",
        "machine": "x86_64",
    }


def test_exact_payload_parses_and_remains_non_authoritative() -> None:
    payload = valid_payload()
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n"
    parsed = PROBE.parse_probe_output(encoded)
    assert parsed == payload
    assert parsed["gap_free_history"] is False
    assert parsed["non_authoritative"] is True
    assert parsed["sequence"] == (
        "ready_trap,singleblock_resume,seccomp_entry,"
        "syscall_exit,tracee_exit"
    )


@pytest.mark.parametrize(
    "mutation",
    (
        lambda row: row.pop("sequence"),
        lambda row: row.__setitem__("extra", 1),
        lambda row: row.__setitem__("supported", 1),
        lambda row: row.__setitem__("non_authoritative", False),
        lambda row: row.__setitem__("gap_free_history", True),
        lambda row: row.__setitem__("ptrace_options", 0x100001),
        lambda row: row.__setitem__("trace_tag", 0),
        lambda row: row.__setitem__("singleblock_request", 32),
        lambda row: row.__setitem__("ready_traps", 0),
        lambda row: row.__setitem__("singleblock_resumes", 2),
        lambda row: row.__setitem__("syscall_number", 40),
        lambda row: row.__setitem__("seccomp_events", 2),
        lambda row: row.__setitem__("syscall_exit_stops", 0),
        lambda row: row.__setitem__("waits", 4),
        lambda row: row.__setitem__("sequence", "syscall_exit,seccomp_entry,tracee_exit"),
        lambda row: row.__setitem__("tracee_exit", True),
        lambda row: row.__setitem__("live_tracees", 1),
        lambda row: row.__setitem__("proc_absent", False),
        lambda row: row.__setitem__("syscall_args", [17, 34, 51, 68, 85, 103]),
        lambda row: row.__setitem__("syscall_args", [True, 34, 51, 68, 85, 102]),
        lambda row: row.__setitem__("syscall_return", 74),
        lambda row: row.__setitem__("exit_ip", row["seccomp_ip"] + 1),
        lambda row: row.__setitem__("exit_sp", row["seccomp_sp"] - 8),
        lambda row: row.__setitem__("machine", "aarch64"),
    ),
)
def test_payload_faults_fail_closed(mutation) -> None:
    payload = deepcopy(valid_payload())
    mutation(payload)
    with pytest.raises(RuntimeError, match="seccomp"):
        PROBE.validate_probe_payload(payload)


@pytest.mark.parametrize(
    "output, message",
    (
        ("", "one complete line"),
        ("{}", "one complete line"),
        ("{}\n{}\n", "one complete line"),
        ("[]\n", "wrong exact shape"),
        ("not-json\n", "malformed JSON"),
    ),
)
def test_output_framing_is_exact(output: str, message: str) -> None:
    with pytest.raises(RuntimeError, match=message):
        PROBE.parse_probe_output(output)


def test_output_caps_and_ascii_are_enforced_before_json_use() -> None:
    with pytest.raises(RuntimeError, match="hard capacity"):
        PROBE.parse_probe_output(" " * PROBE.MAX_OUTPUT_BYTES + "\n")
    with pytest.raises(RuntimeError, match="ASCII"):
        PROBE.parse_probe_output("\N{SNOWMAN}\n")


def test_duplicate_json_keys_are_rejected() -> None:
    encoded = '{"schema_version":1,"schema_version":1}\n'
    with pytest.raises(RuntimeError, match="malformed JSON"):
        PROBE.parse_probe_output(encoded)


@pytest.mark.parametrize("value", (0, -1, True, float("inf"), 31.0))
def test_timeout_contract_rejects_unbounded_values(value) -> None:
    with pytest.raises(ValueError, match="timeout"):
        PROBE._timeout(value)


def test_c_fixture_binds_exact_seccomp_and_syscall_exit_sequence() -> None:
    source = PROBE.PROBE_SOURCE
    for token in (
        "PTRACE_O_TRACESECCOMP",
        "PTRACE_O_TRACESYSGOOD",
        "PTRACE_O_EXITKILL",
        "SECCOMP_RET_TRACE | TRACE_TAG",
        "PTRACE_EVENT_SECCOMP",
        "PTRACE_GETEVENTMSG",
        "PTRACE_GET_SYSCALL_INFO",
        "PTRACE_SYSCALL_INFO_SECCOMP",
        "PTRACE_SYSCALL_INFO_EXIT",
        "PTRACE_SINGLEBLOCK",
        "PTRACE_SYSCALL",
        "PR_SET_PDEATHSIG",
        "MAX_WAITS 8U",
        "WAIT_BUDGET_NS",
        "CLEANUP_BUDGET_NS",
        "kill_and_reap",
        "proc_absent",
        "sigaction(SIGCHLD, &child_action, NULL)",
    ):
        assert token in source
    assert source.count("PTRACE_GET_SYSCALL_INFO") >= 2
    assert source.count("SECCOMP_RET_KILL_PROCESS") >= 2
    assert "__NR_exit" in source
    assert "__NR_exit_group" in source
    assert source.index("PTRACE_EVENT_SECCOMP") < source.index("PTRACE_SYSCALL_INFO_EXIT")
    assert source.index("ptrace(PTRACE_SINGLEBLOCK") < source.index(
        "ptrace(PTRACE_GET_SYSCALL_INFO"
    )
    assert PROBE.PTRACE_OPTIONS == 0x100081
    assert PROBE.PTRACE_SINGLEBLOCK_X86_64 == 33
    assert PROBE.TRACE_TAG == 0x5A5A


def test_docker_lane_is_immutable_and_minimally_isolated() -> None:
    assert PROBE.PINNED_IMAGE.startswith("sha256:")
    assert len(PROBE.PINNED_IMAGE) == 71
    for flag in (
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
    ):
        assert flag in PROBE._DOCKER_ISOLATION_FLAGS
    flags = PROBE._docker_isolation_flags()
    assert flags[-2:] == ("-u", f"{PROBE.os.getuid()}:{PROBE.os.getgid()}")
    script = SCRIPT.read_text(encoding="utf-8")
    assert "directory.chmod" not in script
    assert 'f"{directory}:/work:rw"' in script
    assert 'f"{directory}:/work:ro"' in script
    assert '"--cidfile", str(cidfile)' in script
    assert "cidfile=metadata_directory /" in script
    assert "cidfile=directory /" not in script


def test_container_id_metadata_is_never_inside_the_mounted_workdir(
    monkeypatch,
) -> None:
    monkeypatch.setattr(PROBE.platform, "system", lambda: "Linux")
    monkeypatch.setattr(PROBE.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(PROBE.secrets, "token_hex", lambda _size: "a" * 16)
    monkeypatch.setattr(
        PROBE,
        "_resolve_container_image",
        lambda image, timeout: PROBE.PINNED_IMAGE,
    )
    encoded = json.dumps(
        valid_payload(),
        sort_keys=True,
        separators=(",", ":"),
    ) + "\n"
    calls: list[tuple[list[str], Path]] = []

    def fake_docker(args, *, name, cidfile, deadline):
        calls.append((args, cidfile))
        if "-dumpfullversion" in args:
            return PROBE.subprocess.CompletedProcess(args, 0, "13.2.0\n", "")
        if "probe.c" in args:
            return PROBE.subprocess.CompletedProcess(args, 0, "", "")
        return PROBE.subprocess.CompletedProcess(args, 0, encoded, "")

    monkeypatch.setattr(PROBE, "_run_docker", fake_docker)
    result = PROBE.run_probe(timeout=1.0)
    assert result["supported"] is True
    assert len(calls) == 3
    metadata_parents = {cidfile.parent for _, cidfile in calls}
    assert len(metadata_parents) == 1
    mounts = [
        Path(args[args.index("-v") + 1].split(":", 1)[0])
        for args, _ in calls
        if "-v" in args
    ]
    assert len(mounts) == 2
    assert mounts[0] == mounts[1]
    assert mounts[0] not in metadata_parents


@pytest.mark.parametrize(
    "returncode, stdout, stderr",
    (
        (1, "", "daemon unavailable\n"),
        (0, "", "unexpected diagnostic\n"),
        (0, '"wrong-name"\n', ""),
    ),
)
def test_container_absence_query_fails_closed(
    monkeypatch, returncode: int, stdout: str, stderr: str
) -> None:
    def fake_run(*args, **kwargs):
        return PROBE.subprocess.CompletedProcess(
            args=args[0], returncode=returncode, stdout=stdout, stderr=stderr
        )

    monkeypatch.setattr(PROBE.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="container-absence"):
        PROBE._require_container_absent("cmodels_test_container", 1.0)


def test_container_absence_query_distinguishes_exact_residue(monkeypatch) -> None:
    name = "cmodels_test_container"

    def fake_run(*args, **kwargs):
        return PROBE.subprocess.CompletedProcess(
            args=args[0], returncode=0, stdout=json.dumps(name) + "\n", stderr=""
        )

    monkeypatch.setattr(PROBE.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="residue remains"):
        PROBE._require_container_absent(name, 1.0)


def test_container_absence_query_accepts_only_empty_success(monkeypatch) -> None:
    def fake_run(*args, **kwargs):
        return PROBE.subprocess.CompletedProcess(
            args=args[0], returncode=0, stdout="", stderr=""
        )

    monkeypatch.setattr(PROBE.subprocess, "run", fake_run)
    PROBE._require_container_absent("cmodels_test_container", 1.0)


def test_compile_failure_is_runtime_error_not_unsupported(monkeypatch) -> None:
    monkeypatch.setattr(PROBE.platform, "system", lambda: "Linux")
    monkeypatch.setattr(PROBE.platform, "machine", lambda: "x86_64")

    def fake_run(*args, **kwargs):
        return PROBE.subprocess.CompletedProcess(
            args=args[0], returncode=1, stdout="", stderr="compile failed"
        )

    monkeypatch.setattr(PROBE.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="did not compile") as caught:
        PROBE.run_probe(timeout=1.0, container_image=None)
    assert not isinstance(caught.value, PROBE.ProbeUnsupported)


def test_host_phases_share_one_absolute_work_deadline(monkeypatch) -> None:
    monkeypatch.setattr(PROBE.platform, "system", lambda: "Linux")
    monkeypatch.setattr(PROBE.platform, "machine", lambda: "x86_64")
    deadlines: list[float] = []

    def fake_remaining(deadline: float, operation: str) -> float:
        deadlines.append(deadline)
        return 1.0

    encoded = json.dumps(
        valid_payload(), sort_keys=True, separators=(",", ":")
    ) + "\n"
    calls = iter(
        (
            PROBE.subprocess.CompletedProcess([], 0, "", ""),
            PROBE.subprocess.CompletedProcess([], 0, encoded, ""),
        )
    )

    def fake_run(*args, **kwargs):
        return next(calls)

    monkeypatch.setattr(PROBE, "_remaining_work_seconds", fake_remaining)
    monkeypatch.setattr(PROBE.subprocess, "run", fake_run)
    result = PROBE.run_probe(timeout=1.0, container_image=None)
    assert result["supported"] is True
    assert len(deadlines) == 2
    assert deadlines[0] == deadlines[1]


def test_docker_timeout_runs_verified_bounded_cleanup(monkeypatch, tmp_path) -> None:
    cleaned: list[tuple[str, Path]] = []

    def fake_run(*args, **kwargs):
        raise PROBE.subprocess.TimeoutExpired(args[0], kwargs["timeout"])

    monkeypatch.setattr(PROBE.subprocess, "run", fake_run)
    monkeypatch.setattr(
        PROBE,
        "_verified_container_cleanup",
        lambda name, cidfile: cleaned.append((name, cidfile)),
    )
    cidfile = tmp_path / "probe.cid"
    with pytest.raises(PROBE.subprocess.TimeoutExpired):
        PROBE._run_docker(
            ["image", "true"],
            name="cmodels_test_container",
            cidfile=cidfile,
            deadline=PROBE.time.monotonic() + 1.0,
        )
    assert cleaned == [("cmodels_test_container", cidfile)]


def test_docker_timeout_fails_if_cleanup_is_unverified(monkeypatch, tmp_path) -> None:
    def fake_run(*args, **kwargs):
        raise PROBE.subprocess.TimeoutExpired(args[0], kwargs["timeout"])

    def fail_cleanup(name: str, cidfile: Path) -> None:
        raise RuntimeError("not absent")

    monkeypatch.setattr(PROBE.subprocess, "run", fake_run)
    monkeypatch.setattr(PROBE, "_verified_container_cleanup", fail_cleanup)
    with pytest.raises(RuntimeError, match="cleanup could not be verified"):
        PROBE._run_docker(
            ["image", "true"],
            name="cmodels_test_container",
            cidfile=tmp_path / "probe.cid",
            deadline=PROBE.time.monotonic() + 1.0,
        )


def test_verified_cleanup_removes_only_the_owned_container_id(
    monkeypatch,
    tmp_path,
) -> None:
    container_id = "a" * 64
    commands: list[list[str]] = []
    checked_ids: list[str] = []
    checked_names: list[str] = []

    def fake_run(args, **kwargs):
        commands.append(args)
        return PROBE.subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(PROBE, "_read_container_id", lambda cidfile: container_id)
    monkeypatch.setattr(PROBE.subprocess, "run", fake_run)
    monkeypatch.setattr(
        PROBE,
        "_require_container_id_absent",
        lambda value, timeout: checked_ids.append(value),
    )
    monkeypatch.setattr(
        PROBE,
        "_require_container_absent",
        lambda value, timeout: checked_names.append(value),
    )
    PROBE._verified_container_cleanup("cmodels_test_container", tmp_path / "id")
    assert commands == [["docker", "container", "rm", "--force", container_id]]
    assert checked_ids == [container_id]
    assert checked_names == ["cmodels_test_container"]


def test_live_pinned_image_calibrates_exact_ordering_and_zero_residue() -> None:
    try:
        result = PROBE.run_probe(timeout=10.0)
    except (OSError, PROBE.ProbeUnsupported) as exc:
        pytest.skip(str(exc))

    assert result["backend"] == PROBE.BACKEND
    assert result["execution_lane"] == "immutable_container"
    assert result["container_image"] == PROBE.PINNED_IMAGE
    assert result["compiler"].startswith("gcc 13.")
    assert result["supported"] is True
    assert result["seccomp_events"] == 1
    assert result["syscall_exit_stops"] == 1
    assert result["ready_traps"] == 1
    assert result["singleblock_resumes"] == 1
    assert result["singleblock_request"] == PROBE.PTRACE_SINGLEBLOCK_X86_64
    assert result["seccomp_ip"] == result["exit_ip"]
    assert result["seccomp_sp"] == result["exit_sp"]
    assert result["syscall_return"] == result["tracee_pid"]
    assert result["syscall_args"] == list(PROBE.SYSCALL_ARGS)
    assert result["tracee_exit"] == 0
    assert result["reaped"] is True
    assert result["proc_absent"] is True
    assert result["live_tracees"] == 0
    assert result["gap_free_history"] is False
    assert result["non_authoritative"] is True
