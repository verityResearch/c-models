import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest


REPO = Path(__file__).resolve().parents[2]
ADMISSION = REPO / "scripts" / "swan_runner_admission.py"
START_HOOK = REPO / "scripts" / "swan_runner_job_started.sh"
COMPLETE_HOOK = REPO / "scripts" / "swan_runner_job_completed.sh"
CONTROL = REPO / "scripts" / "swan_runner_control.sh"
SYSTEMD = REPO / "scripts" / "systemd"
CONFIG = REPO / "scripts" / "config"


def _executable(path: Path, body: str) -> Path:
    path.write_text("#!/bin/sh\n" + body, encoding="utf-8")
    path.chmod(0o755)
    return path


def _fixture(tmp_path: Path, *, gpu: str = "", containers: str = "") -> dict[str, Path]:
    mount = tmp_path / "mount"
    mount.mkdir()
    process_snapshot = tmp_path / "processes.txt"
    process_snapshot.write_text("1 init\n", encoding="utf-8")
    nvidia_smi = _executable(tmp_path / "nvidia-smi", f"printf '%s' {gpu!r}\n")
    docker = _executable(tmp_path / "docker", f"printf '%s' {containers!r}\n")
    findmnt = _executable(tmp_path / "findmnt", f"printf '%s\\n' {str(mount)!r}\n")
    return {
        "mount": mount,
        "drain": tmp_path / "drain",
        "shutdown": tmp_path / "scheduled-shutdown",
        "processes": process_snapshot,
        "nvidia_smi": nvidia_smi,
        "docker": docker,
        "findmnt": findmnt,
        "lock": tmp_path / "heavy.lock",
        "state": tmp_path / "lease.json",
    }


def _command(paths: dict[str, Path], mode: str = "check") -> list[str]:
    return [
        sys.executable,
        str(ADMISSION),
        mode,
        "--drain-marker",
        str(paths["drain"]),
        "--shutdown-marker",
        str(paths["shutdown"]),
        "--mount-path",
        str(paths["mount"]),
        "--process-snapshot",
        str(paths["processes"]),
        "--nvidia-smi",
        str(paths["nvidia_smi"]),
        "--docker",
        str(paths["docker"]),
        "--findmnt",
        str(paths["findmnt"]),
        "--lock-file",
        str(paths["lock"]),
        "--state-file",
        str(paths["state"]),
        "--max-hold-seconds",
        "30",
    ]


def test_shutdown_probe_error_fails_closed(tmp_path: Path) -> None:
    paths = _fixture(tmp_path)
    invalid_parent = tmp_path / "not-a-directory"
    invalid_parent.write_text("fixture")
    paths["shutdown"] = invalid_parent / "scheduled"
    result = _run(paths)
    assert result.returncode == 70, result.stderr
    assert "cannot inspect scheduled shutdown" in result.stderr


def _run(paths: dict[str, Path], mode: str = "check") -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        _command(paths, mode),
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=10,
    )


def test_idle_host_is_admitted(tmp_path: Path) -> None:
    paths = _fixture(tmp_path)
    result = _run(paths)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report == {
        "containers": [],
        "gpu_compute_processes": [],
        "migration_processes": [],
        "mount": str(paths["mount"]),
        "status": "idle",
    }


@pytest.mark.parametrize("kind", ["file", "directory", "dangling-link"])
def test_scheduled_shutdown_rejects_before_probes(tmp_path: Path, kind: str) -> None:
    paths = _fixture(tmp_path)
    if kind == "file":
        paths["shutdown"].write_text("USEC=1\nMODE=reboot\n")
    elif kind == "directory":
        paths["shutdown"].mkdir()
    else:
        paths["shutdown"].symlink_to(tmp_path / "missing")
    paths["nvidia_smi"].unlink()
    command = _command(paths) + ["--ignore-drain"]
    result = subprocess.run(command, capture_output=True, text=True, timeout=10)
    assert result.returncode == 75, result.stderr
    assert "scheduled shutdown" in result.stderr


@pytest.mark.parametrize("kind", ("missing", "file", "symlink"))
def test_mount_requires_a_direct_directory(tmp_path: Path, kind: str) -> None:
    paths = _fixture(tmp_path)
    paths["mount"].rmdir()
    if kind == "file":
        paths["mount"].write_text("not a directory\n", encoding="utf-8")
    elif kind == "symlink":
        target = tmp_path / "real-mount"
        target.mkdir()
        paths["mount"].symlink_to(target, target_is_directory=True)
    result = _run(paths)
    assert result.returncode == 70, result.stdout
    assert "durable work mount descriptor access failed" in result.stderr


@pytest.mark.skipif(os.geteuid() == 0, reason="root bypasses directory permissions")
@pytest.mark.parametrize("mode", (0o111, 0o444), ids=("traverse-only", "read-only"))
def test_mount_requires_read_and_traverse(tmp_path: Path, mode: int) -> None:
    paths = _fixture(tmp_path)
    paths["mount"].chmod(mode)
    try:
        result = _run(paths)
    finally:
        paths["mount"].chmod(0o700)
    assert result.returncode == 70, result.stdout
    assert "durable work mount descriptor access failed" in result.stderr


def test_service_mount_check_needs_no_heavy_privileges(tmp_path: Path) -> None:
    paths = _fixture(tmp_path)
    paths["drain"].touch()
    paths["nvidia_smi"].unlink()
    paths["docker"].unlink()
    paths["processes"].unlink()
    result = _run(paths, "check-mount")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {
        "mount": str(paths["mount"]),
        "status": "accessible",
    }


def test_drain_marker_rejects_before_other_probes(tmp_path: Path) -> None:
    paths = _fixture(tmp_path)
    paths["drain"].touch()
    paths["nvidia_smi"].unlink()
    result = _run(paths)
    assert result.returncode == 75
    assert "drain marker is present" in result.stderr


def test_dangling_drain_marker_fails_closed(tmp_path: Path) -> None:
    paths = _fixture(tmp_path)
    paths["drain"].symlink_to(tmp_path / "missing-target")
    paths["nvidia_smi"].unlink()
    result = _run(paths)
    assert result.returncode == 75, result.stderr
    assert "drain marker is present" in result.stderr


def test_uninspectable_drain_marker_fails_closed(tmp_path: Path) -> None:
    paths = _fixture(tmp_path)
    invalid_parent = tmp_path / "not-a-directory"
    invalid_parent.write_text("fixture", encoding="utf-8")
    paths["drain"] = invalid_parent / "drain"
    result = _run(paths)
    assert result.returncode == 70, result.stderr
    assert "cannot inspect drain marker" in result.stderr


def test_storage_migration_rejects(tmp_path: Path) -> None:
    paths = _fixture(tmp_path)
    paths["processes"].write_text(
        "812 rsync -aHAXS /drive/ user@swan:/drive/\n",
        encoding="utf-8",
    )
    result = _run(paths)
    assert result.returncode == 75
    assert "storage migration is active" in result.stderr
    assert "812" in result.stderr


def test_preexisting_gpu_compute_rejects(tmp_path: Path) -> None:
    paths = _fixture(tmp_path, gpu="GPU-abc, 991, python, 2048 MiB\\n")
    result = _run(paths)
    assert result.returncode == 75
    assert "GPU compute is active" in result.stderr
    assert "991" in result.stderr


def test_running_container_rejects(tmp_path: Path) -> None:
    paths = _fixture(tmp_path, containers="2e8f3c\\n")
    result = _run(paths)
    assert result.returncode == 75
    assert "Docker containers are active" in result.stderr
    assert "2e8f3c" in result.stderr


def test_probe_failure_is_fail_closed(tmp_path: Path) -> None:
    paths = _fixture(tmp_path)
    paths["docker"].write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    result = _run(paths)
    assert result.returncode == 70
    assert "Docker probe failed" in result.stderr


def test_wrong_mount_is_fail_closed(tmp_path: Path) -> None:
    paths = _fixture(tmp_path)
    paths["findmnt"].write_text("#!/bin/sh\nprintf '/mnt/other\\n'\n", encoding="utf-8")
    result = _run(paths)
    assert result.returncode == 70
    assert "durable work mount is unavailable" in result.stderr


def test_start_holds_exclusive_lease_until_stop(tmp_path: Path) -> None:
    paths = _fixture(tmp_path)
    started = _run(paths, "start")
    assert started.returncode == 0, started.stderr
    state = json.loads(paths["state"].read_text(encoding="utf-8"))
    assert state["holder_pid"] > 1

    lock_fd = os.open(paths["lock"], os.O_RDWR | os.O_CREAT, 0o600)
    try:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            raise AssertionError("heavy-job lease was not held")
    finally:
        os.close(lock_fd)

    stopped = _run(paths, "stop")
    assert stopped.returncode == 0, stopped.stderr
    deadline = time.monotonic() + 5
    while paths["state"].exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not paths["state"].exists()

    lock_fd = os.open(paths["lock"], os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        os.close(lock_fd)


def test_job_hooks_use_only_installed_fail_closed_admission() -> None:
    assert START_HOOK.read_text(encoding="utf-8").splitlines()[-2:] == [
        "exec /usr/bin/python3 \\",
        "  /usr/local/libexec/c-models/swan_runner_admission.py start",
    ]
    assert COMPLETE_HOOK.read_text(encoding="utf-8").splitlines()[-2:] == [
        "exec /usr/bin/python3 \\",
        "  /usr/local/libexec/c-models/swan_runner_admission.py stop",
    ]


def test_control_and_heavy_units_partition_host_authority() -> None:
    control = (SYSTEMD / "actions.runner.TonyRHouston-c-models.swan-control.service").read_text(
        encoding="utf-8"
    )
    heavy = (SYSTEMD / "actions.runner.TonyRHouston-c-models.swan-heavy.service").read_text(
        encoding="utf-8"
    )
    assert "User=github-runner-swan-control" in control
    assert "AllowedCPUs=12-13,26-27" in control
    assert "MemoryMax=20G" in control
    assert "CUDA_VISIBLE_DEVICES=-1" in control
    assert "docker.service" not in control
    assert "ACTIONS_RUNNER_HOOK_JOB_STARTED" not in control

    assert "User=github-runner-swan-heavy" in heavy
    assert "AllowedCPUs=0-11,14-25" in heavy
    assert "MemoryMax=320G" in heavy
    assert "Requires=docker.service" in heavy
    assert "ConditionPathExists=!/var/lib/c-models-ci/drain" in heavy
    assert "ACTIONS_RUNNER_HOOK_JOB_STARTED" in heavy
    assert heavy.count("GPU-") == 4
    assert "PIP_CACHE_DIR=/drive/c-models-ci/pip-cache" in heavy
    assert "PIP_DISABLE_PIP_VERSION_CHECK=1" in heavy
    assert "PIP_NO_INPUT=1" in heavy
    assert "RuntimeDirectory=c-models-ci/swan-heavy" in heavy


def test_runner_services_bind_generated_path_file() -> None:
    expected_path = (
        "/opt/cmodels-python-3.12/bin:/usr/local/sbin:/usr/local/bin:"
        "/usr/sbin:/usr/bin:/sbin:/bin:/snap/bin\n"
    )
    template = (CONFIG / "swan-runner-path").read_text(encoding="utf-8")
    assert template == expected_path

    for runner in ("control", "heavy"):
        unit = (
            SYSTEMD
            / f"actions.runner.TonyRHouston-c-models.swan-{runner}.service"
        ).read_text(encoding="utf-8")
        assert (
            "ExecStartPre=/usr/bin/cmp --silent "
            "/usr/local/libexec/c-models/swan-runner-path "
            f"/opt/actions-runner-swan-{runner}/.path"
        ) in unit
        assert f"Environment=PATH={expected_path.strip()}" in unit


def test_runner_services_check_mount_as_their_own_account() -> None:
    for runner in ("control", "heavy"):
        unit = (
            SYSTEMD
            / f"actions.runner.TonyRHouston-c-models.swan-{runner}.service"
        ).read_text(encoding="utf-8")
        assert f"User=github-runner-swan-{runner}" in unit
        assert (
            "ExecStartPre=/usr/bin/python3 "
            "/usr/local/libexec/c-models/swan_runner_admission.py check-mount"
        ) in unit


def test_operator_control_fails_closed_around_active_jobs() -> None:
    source = CONTROL.read_text(encoding="utf-8")
    assert "touch \"$marker\"" in source
    assert "Runner.Worker" in source
    assert "exit 75" in source
    assert 'check --ignore-drain' in source
    assert 'rm -f "$marker"' in source
    assert source.index('check --ignore-drain') < source.index('rm -f "$marker"')


def test_heavy_credential_and_restart_templates_are_narrow() -> None:
    ssh_config = (CONFIG / "swan-heavy-ssh-config").read_text(encoding="utf-8")
    assert ssh_config.count("Host ") == 1
    assert "Host github-llama-cmodels" in ssh_config
    assert "HostName github.com" in ssh_config
    assert "HostKeyAlias github.com" in ssh_config
    assert "IdentityFile /home/user-runner-swan-heavy/.ssh/" in ssh_config
    assert "IdentitiesOnly yes" in ssh_config
    assert "StrictHostKeyChecking yes" in ssh_config

    needrestart = (
        CONFIG / "c-models-swan-actions-runners-needrestart.conf"
    ).read_text(encoding="utf-8")
    assert "swan-(?:control|heavy)" in needrestart
    assert "override_rc" in needrestart
    assert "onyx" not in needrestart
    assert "runner.*" not in needrestart
