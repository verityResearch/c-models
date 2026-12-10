"""Maple provisioning stays isolated and unavailable until admission is reviewed."""

from pathlib import Path
import os
import subprocess

import pytest


REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts/stage_maple_runner.sh"
UNIT = REPO / "scripts/systemd/c-models-maple-staged.service"
ARCHIVE_SHA256 = "70920811a4f8ad4328818682bca5c6469c1c942fab52448868071d0063816613"


def test_shell_rejects_unknown_or_extra_roles_before_provisioning():
    subprocess.run(["bash", "-n", str(SCRIPT)], check=True)
    for args in ([], ["family"], ["maple-heavy"], ["maple-family", "extra"]):
        result = subprocess.run(["bash", str(SCRIPT), *args], capture_output=True)
        assert result.returncode == 64


def test_staged_service_is_cpu_bounded_gpu_hidden_and_startup_denied():
    unit = UNIT.read_text()
    assert "User=github-runner-maple-family" in unit
    assert "WorkingDirectory=/opt/actions-runner-maple-family" in unit
    assert "ExecStartPre=/bin/false" in unit
    assert "ExecStart=/opt/actions-runner-maple-family/runsvc.sh" in unit
    assert "AllowedCPUs=0-3,7-9,13-15,19-20,24-27,31-33,37-39,43-44" in unit
    assert "CPUQuota=800%" in unit
    assert "MemoryHigh=24G" in unit
    assert "MemoryMax=32G" in unit
    assert "TasksMax=4096" in unit
    assert "Environment=CUDA_VISIBLE_DEVICES=-1" in unit
    assert "Environment=NVIDIA_VISIBLE_DEVICES=void" in unit
    assert "Environment=PATH=/opt/cmodels-python-3.12/bin:" in unit
    assert "UMask=0027" in unit
    assert "Restart=no" in unit
    assert "SupplementaryGroups" not in unit
    assert "[Install]" not in unit
    assert "/drive" not in unit


@pytest.fixture
def staging_host(tmp_path):
    """Replace all mutation tools and absolute targets; never change this host."""
    source = tmp_path / "source"
    (source / "systemd").mkdir(parents=True)
    root = tmp_path / "host"
    for directory in ("opt", "var/lib", "var/cache", "home", "etc/systemd/system"):
        (root / directory).mkdir(parents=True, exist_ok=True)
    replacements = ("/opt/", "/var/lib/", "/var/cache/", "/home/", "/etc/systemd/system/")

    def relocate(text):
        for prefix in replacements:
            text = text.replace(prefix, f"{root}{prefix}")
        return text

    script = source / SCRIPT.name
    script.write_text(relocate(SCRIPT.read_text()))
    (source / "systemd" / UNIT.name).write_text(relocate(UNIT.read_text()))
    python_dir = root / "opt/cmodels-python-3.12/bin"
    python_dir.mkdir(parents=True)
    python = python_dir / "python3.12"
    python.write_text('#!/bin/bash\nexit "${MOCK_PYTHON_STATUS:-0}"\n')
    python.chmod(0o755)
    (python_dir / "python3").symlink_to("python3.12")
    log = tmp_path / "calls.log"
    log.touch()
    config = tmp_path / "config.sh"
    config.write_text('''#!/bin/bash
printf 'config %s\\n' "$*" >> "$CALL_LOG"
printf '%s\\n' "$PATH" > .path
if [[ ${MOCK_PATH_DRIFT:-0} == 1 ]]; then printf '/wrong/path\\n' > .path; fi
exit "${MOCK_CONFIG_STATUS:-0}"
''')
    config.chmod(0o755)
    fake = tmp_path / "bin"
    fake.mkdir()
    programs = {
        "id": '#!/bin/bash\nprintf "%s\\n" "${MOCK_UID:-0}"\n',
        "hostname": '#!/bin/bash\nprintf "%s\\n" "${MOCK_HOSTNAME:-maple}"\n',
        "getent": '''#!/bin/bash
if [[ $1 == passwd && ${MOCK_ACCOUNT_EXISTS:-0} == 1 ]]; then exit 0; fi
if [[ $1 == group && ${MOCK_GROUP_EXISTS:-0} == 1 ]]; then exit 0; fi
exit "${MOCK_GETENT_STATUS:-2}"
''',
        "findmnt": '''#!/bin/bash
case "$*" in
  */var/lib/c-models-ci*) printf '%s\\n' "${MOCK_NESTED_MOUNT:-/}";;
  *) printf '%s\\n' "${MOCK_MOUNT:-/}";;
esac
''',
        "curl": '''#!/bin/bash
printf 'curl %s\\n' "$*" >> "$CALL_LOG"
while [[ $# -gt 0 ]]; do
  if [[ $1 == --output ]]; then output=$2; shift 2; else shift; fi
done
/usr/bin/touch "$output"
exit "${MOCK_CURL_STATUS:-0}"
''',
        "sha256sum": '''#!/bin/bash
IFS= read -r input
printf 'hash %s\\n' "$input" >> "$CALL_LOG"
exit "${MOCK_HASH_STATUS:-0}"
''',
        "useradd": '#!/bin/bash\nprintf "useradd %s\\n" "$*" >> "$CALL_LOG"\n',
        "chown": '#!/bin/bash\nprintf "chown %s\\n" "$*" >> "$CALL_LOG"\n',
        "install": '''#!/bin/bash
printf 'install %s\\n' "$*" >> "$CALL_LOG"
args=()
while [[ $# -gt 0 ]]; do
  case $1 in -o|-g) shift 2;; *) args+=("$1"); shift;; esac
done
exec /usr/bin/install "${args[@]}"
''',
        "tar": '''#!/bin/bash
printf 'tar %s\\n' "$*" >> "$CALL_LOG"
while [[ $# -gt 0 ]]; do
  if [[ $1 == --directory ]]; then destination=$2; shift 2; else shift; fi
done
/usr/bin/cp "$CONFIG_STUB" "$destination/config.sh"
# Official archive metadata restores the extraction root to mode 0755.
/usr/bin/chmod 0755 "$destination"
''',
        "sudo": '''#!/bin/bash
[[ $1 == -u ]] || exit 91
shift 2
exec "$@"
''',
        "systemctl": '#!/bin/bash\nprintf "systemctl %s\\n" "$*" >> "$CALL_LOG"\n',
    }
    for name, body in programs.items():
        path = fake / name
        path.write_text(body)
        path.chmod(0o755)

    def run(*, token="FRESH_REGISTRATION_TOKEN\n", **overrides):
        result = subprocess.run(
            ["bash", str(script), "maple-family"], input=token,
            env={**os.environ, "PATH": f"{fake}:{os.environ['PATH']}",
                 "CALL_LOG": str(log), "CONFIG_STUB": str(config), **overrides},
            capture_output=True, text=True, timeout=10,
        )
        return result, log.read_text()

    return root, run


@pytest.mark.parametrize("overrides", [
    {"MOCK_UID": "1000"}, {"MOCK_HOSTNAME": "swan"},
    {"MOCK_ACCOUNT_EXISTS": "1"}, {"MOCK_GROUP_EXISTS": "1"},
    {"MOCK_GETENT_STATUS": "1"}, {"MOCK_PYTHON_STATUS": "1"},
    {"MOCK_MOUNT": "/other-disk"},
])
def test_preflight_denials_never_mutate_host(staging_host, overrides):
    _, run = staging_host
    result, calls = run(**overrides)
    assert result.returncode != 0
    assert calls == ""


@pytest.mark.parametrize("target", [
    "opt/actions-runner-maple-family", "var/lib/c-models-ci/maple-family-work",
    "home/github-runner-maple-family", "etc/systemd/system/c-models-maple-staged.service",
])
@pytest.mark.parametrize("broken_symlink", [False, True])
def test_existing_targets_are_preserved(staging_host, target, broken_symlink):
    root, run = staging_host
    path = root / target
    path.parent.mkdir(parents=True, exist_ok=True)
    if broken_symlink:
        path.symlink_to(root / "missing")
    else:
        path.write_text("owner artifact")
    result, calls = run()
    assert result.returncode != 0
    assert calls == ""
    assert path.is_symlink() if broken_symlink else path.read_text() == "owner artifact"


@pytest.mark.parametrize("token", ["", "\n", " \n", "two tokens\n"])
def test_missing_or_malformed_token_is_rejected_before_mutations(staging_host, token):
    _, run = staging_host
    result, calls = run(token=token)
    assert result.returncode != 0
    assert calls == ""


def test_missing_isolated_alias_fails_with_actionable_instruction(staging_host):
    root, run = staging_host
    (root / "opt/cmodels-python-3.12/bin/python3").unlink()
    result, calls = run()
    assert result.returncode != 0
    assert "python3" in result.stderr and "alias" in result.stderr
    assert calls == ""


def test_existing_nested_mount_is_not_rootfs(staging_host):
    root, run = staging_host
    (root / "var/lib/c-models-ci").mkdir()
    result, calls = run(MOCK_NESTED_MOUNT="/another-disk")
    assert result.returncode != 0
    assert calls == ""


@pytest.mark.parametrize("target", [
    "var/lib/c-models-ci", "var/cache/c-models-ci",
    "var/cache/c-models-ci/actions-runner-linux-x64-2.337.0.tar.gz",
])
def test_symlinked_parent_or_archive_is_refused(staging_host, target):
    root, run = staging_host
    path = root / target
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(root / "missing")
    result, calls = run()
    assert result.returncode != 0
    assert calls == ""
    assert path.is_symlink()


def test_cached_archive_is_still_verified(staging_host):
    root, run = staging_host
    archive = root / "var/cache/c-models-ci/actions-runner-linux-x64-2.337.0.tar.gz"
    archive.parent.mkdir()
    archive.write_bytes(b"mocked archive")
    result, calls = run()
    assert result.returncode == 0, result.stderr
    assert "curl " not in calls
    assert ARCHIVE_SHA256 in calls
    assert calls.index("hash ") < calls.index("tar ")


@pytest.mark.parametrize("overrides", [{"MOCK_HASH_STATUS": "1"}, {"MOCK_CURL_STATUS": "1"}])
def test_archive_failure_cannot_create_account_or_register(staging_host, overrides):
    _, run = staging_host
    result, calls = run(**overrides)
    assert result.returncode != 0
    assert "useradd " not in calls
    assert "config " not in calls
    assert "systemctl " not in calls


def test_success_stages_only_and_binds_path_without_credentials(staging_host):
    root, run = staging_host
    result, calls = run()
    assert result.returncode == 0, result.stderr
    assert "--user-group --create-home --shell /usr/sbin/nologin github-runner-maple-family" in calls
    assert "--labels c-models-staged,maple,maple-family" in calls
    assert "--token FRESH_REGISTRATION_TOKEN" in calls
    assert ARCHIVE_SHA256 in calls
    assert calls.index("hash ") < calls.index("useradd ") < calls.index("config ")
    assert "--no-same-owner" in calls
    assert "systemctl daemon-reload" in calls
    assert "systemctl start" not in calls and "systemctl enable" not in calls
    assert "--groups" not in calls and "usermod" not in calls
    assert "trusted-push" not in calls and "c-models-ci," not in calls
    assert "FRESH_REGISTRATION_TOKEN" not in result.stdout + result.stderr
    unit = (root / "etc/systemd/system/c-models-maple-staged.service").read_text()
    expected_path = next(line.removeprefix("Environment=PATH=") for line in unit.splitlines()
                         if line.startswith("Environment=PATH="))
    assert (root / "opt/actions-runner-maple-family/.path").read_text() == expected_path + "\n"


def test_archive_cannot_leave_runner_installation_world_traversable(staging_host):
    root, run = staging_host
    result, _ = run()
    assert result.returncode == 0, result.stderr
    assert (root / "opt/actions-runner-maple-family").stat().st_mode & 0o777 == 0o750


@pytest.mark.parametrize("overrides", [{"MOCK_CONFIG_STATUS": "1"}, {"MOCK_PATH_DRIFT": "1"}])
def test_registration_or_path_failure_does_not_activate(staging_host, overrides):
    _, run = staging_host
    result, calls = run(**overrides)
    assert result.returncode != 0
    assert "systemctl start" not in calls and "systemctl enable" not in calls
    assert "STAGED:" not in result.stdout
