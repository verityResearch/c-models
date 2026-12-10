"""Provisioning contracts: new listeners cannot pick up trusted work yet."""
from pathlib import Path
import os
import shlex
import subprocess
import pytest

REPO = Path(__file__).resolve().parents[2]


def test_staging_shell_parses_and_rejects_unknown_role():
    script = REPO / "scripts/stage_swan_runner.sh"
    subprocess.run(["bash", "-n", str(script)], check=True)
    result = subprocess.run(["bash", str(script), "heavy"], capture_output=True)
    assert result.returncode == 64


def test_staging_denies_service_activation_and_trusted_routing():
    script = (REPO / "scripts/stage_swan_runner.sh").read_text()
    unit = (REPO / "scripts/systemd/c-models-swan-staged@.service").read_text()
    assert '--labels "c-models-staged,swan,$name"' in script
    assert 'sha256sum --check --status' in script
    assert 'systemctl enable' not in script
    assert 'systemctl start' not in script
    assert 'ExecStartPre=/usr/bin/false' in unit
    assert '[Install]' not in unit
    assert 'SupplementaryGroups=docker' not in unit


@pytest.mark.parametrize("path", [".github/workflows/ci.yml", ".github/ci/trusted-two-host-workflow.yml"])
def test_trusted_routing_requires_on_label(path):
    import yaml
    workflow = yaml.safe_load((REPO / path).read_text())
    hosted = {"test-macos", "pull-request-tests", "pull-request-static", "pull-request-shards"}
    shared = {"governance", "trusted-linux"} | hosted
    names = set(workflow["jobs"])
    assert names in (shared | {"test", "trusted-family"}, shared | {"trusted-shard"})
    assert workflow["jobs"]["pull-request-shards"]["runs-on"] == "ubuntu-latest"
    trusted = names - hosted
    for name in trusted:
        assert {"self-hosted", "Linux", "X64", "c-models-ci", "trusted-push", "on"} <= set(
            workflow["jobs"][name]["runs-on"])


def _run_availability_wrapper(
    tmp_path,
    *,
    mode="drain",
    ssh_status=0,
    inventory='{"runners":[{"name":"swan-heavy","id":31}]}',
    inventory_status=0,
    label_status=0,
):
    log = tmp_path / "calls"
    fake = tmp_path / "bin"
    fake.mkdir()
    programs = {
        "ssh": '#!/bin/bash\necho "ssh $*" >> "$CALL_LOG"\nexit "$SSH_STATUS"\n',
        "gh": '''#!/bin/bash
echo "gh $*" >> "$CALL_LOG"
if [[ "$*" == *--slurp* ]]; then
  echo 'unknown flag: --slurp' >&2
  exit 1
fi
case "$*" in
  *--paginate*)
    printf '%s\\n' "$INVENTORY"
    exit "$INVENTORY_STATUS"
    ;;
  *'--method POST'*) exit "$LABEL_STATUS" ;;
  *) echo '{"labels":[{"name":"on"}]}' ;;
esac
''',
    }
    for name, body in programs.items():
        path = fake / name
        path.write_text(body)
        path.chmod(0o755)
    result = subprocess.run(
        ["bash", str(REPO / "scripts/swan_ci_on.sh"), mode],
        env={**os.environ, "PATH": f"{fake}:{os.environ['PATH']}",
             "CALL_LOG": str(log), "SSH_STATUS": str(ssh_status),
             "INVENTORY": inventory, "INVENTORY_STATUS": str(inventory_status),
             "LABEL_STATUS": str(label_status)},
        capture_output=True, text=True, timeout=10,
    )
    return result, log.read_text()


@pytest.mark.parametrize("mode,ssh_status,label_status,expected_calls", [
    ("drain", 0, 0, 1),
    ("drain", 75, 0, 1),
    ("resume", 0, 0, 2),
    ("resume", 0, 23, 3),
])
def test_availability_wrapper_uses_strict_configured_alias_for_every_ssh(
    tmp_path, mode, ssh_status, label_status, expected_calls,
):
    result, calls = _run_availability_wrapper(
        tmp_path, mode=mode, ssh_status=ssh_status, label_status=label_status,
    )
    assert result.returncode == (70 if label_status else ssh_status)
    ssh_calls = [shlex.split(line) for line in calls.splitlines()
                 if line.startswith("ssh ")]
    assert len(ssh_calls) == expected_calls
    for argv in ssh_calls:
        assert argv[:8] == [
            "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
            "-o", "StrictHostKeyChecking=yes", "swan",
        ]
        assert "HostKeyAlias=swan" not in argv
        assert not any("swan.lan" in argument for argument in argv)
    if label_status:
        assert ssh_calls[-1][-1] == "drain"
        assert "--method POST" in calls


@pytest.mark.parametrize("mode,ssh_status,expected,mutation", [
    ("drain", 75, 75, "DELETE"),
    ("drain", 255, 255, None),
    ("resume", 75, 75, None),
    ("resume", 0, 0, "POST"),
])
def test_availability_wrapper_preserves_busy_and_unreachable_hosts(
    tmp_path, mode, ssh_status, expected, mutation
):
    result, calls = _run_availability_wrapper(
        tmp_path, mode=mode, ssh_status=ssh_status,
    )
    assert result.returncode == expected, result.stderr
    if mutation:
        assert f"--method {mutation}" in calls
        assert calls.index("ssh ") < calls.index(f"--method {mutation}")
    else:
        assert "--method" not in calls
    assert "swan-control" not in calls


def test_availability_wrapper_accepts_paginated_inventory_on_older_gh(tmp_path):
    result, calls = _run_availability_wrapper(
        tmp_path,
        inventory=(
            '{"runners":[{"name":"swan-control","id":30}]}\n'
            '{"runners":[{"name":"swan-heavy","id":31}]}'
        ),
    )
    assert result.returncode == 0, result.stderr
    assert "--paginate" in calls
    assert "--slurp" not in calls
    assert "--method DELETE repos/TonyRHouston/c-models/actions/runners/31/labels/on" in calls


@pytest.mark.parametrize("mode", ["drain", "resume"])
@pytest.mark.parametrize("inventory,inventory_status", [
    ('{"runners":[{"name":"swan-heavy","id":31}]}', 23),
    ('{"runners":[{"name":"swan-heavy","id":31}]}\n{', 0),
    ('', 0),
    ('{"runners":[]}', 0),
    ('{"runners":null}', 0),
    ('{"runners":[{"name":"swan-heavy","id":31}]}\n'
     '{"runners":[{"name":"swan-heavy","id":32}]}', 0),
])
def test_availability_wrapper_rejects_invalid_inventory_before_host_mutation(
    tmp_path, mode, inventory, inventory_status,
):
    result, calls = _run_availability_wrapper(
        tmp_path, mode=mode, inventory=inventory, inventory_status=inventory_status,
    )
    assert result.returncode != 0
    assert "unknown flag" not in result.stderr
    assert "ssh " not in calls
    assert "--method" not in calls
