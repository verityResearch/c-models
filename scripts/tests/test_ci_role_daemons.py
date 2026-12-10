"""Mocked experiment contracts; never launch daemons or workload containers."""

import ast
import copy
import json
import os
import stat
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from audits import probe_ci_role_daemons as probe


@pytest.fixture
def roles(tmp_path):
    return probe.role_specs(tmp_path / "trial", "012345abcdef")


def test_role_roots_endpoints_and_parent_hierarchy_are_disjoint(roles):
    a, b = roles
    for key in ("socket", "data", "exec", "pidfile", "config", "slice", "service"):
        assert a[key] != b[key]
    assert a["aggregate"] == b["aggregate"] == "cmtrial012345abcdef.slice"
    assert a["slice"] == "cmtrial012345abcdef-a.slice"
    assert a["cgroup"] == "/cmtrial012345abcdef.slice/cmtrial012345abcdef-a.slice"


@pytest.mark.parametrize("token", ["", "../x", "a-b", "A" * 12, "a" * 13])
def test_reject_unbounded_or_path_injected_trial_identity(tmp_path, token):
    with pytest.raises(ValueError):
        probe.role_specs(tmp_path, token)


def test_daemon_config_never_reuses_default_state_or_network(roles):
    for role in roles:
        config = probe.daemon_config(role)
        assert config["hosts"] == ["unix://" + role["socket"]]
        assert config["group"] == "root"
        assert config["bridge"] == "none"
        for key in ("iptables", "ip6tables", "ip-forward", "ip-masq", "userland-proxy", "live-restore"):
            assert config[key] is False
        assert "containerd" not in config  # managed, never host containerd
        assert config["cgroup-parent"] == role["slice"]
        assert config["exec-opts"] == ["native.cgroupdriver=systemd"]
        assert config["features"] == {"containerd-snapshotter": True, "cdi": False}
        assert config["storage-driver"] == "overlayfs"


@pytest.mark.parametrize("change", [{}, {"Driver": "overlay2"}, {"Driver": "native"}, {"Driver": None},
                                   {"DriverStatus": None}, {"DriverStatus": []},
                                   {"DriverStatus": [["driver-type", "overlayfs"]]},
                                   {"DriverStatus": [["driver-type", "io.containerd.snapshotter.v1"]] * 2},
                                   {"DockerRootDir": "/var/lib/docker"}, {"DockerRootDir": None}])
def test_backend_receipt_requires_exact_actual_private_store(roles, change):
    info = {"Driver": "overlayfs", "DriverStatus": [["driver-type", "io.containerd.snapshotter.v1"]],
            "DockerRootDir": roles[0]["data"], **change}
    if change:
        with pytest.raises(RuntimeError):
            probe.image_store_receipt(info, roles[0])
    else:
        receipt = probe.image_store_receipt(info, roles[0])
        assert receipt == {"driver": "overlayfs", "driver_status": info["DriverStatus"], "root": roles[0]["data"]}


def test_actual_daemon_identity_rejects_unknown_backend_before_pid_observations(tmp_path, roles, monkeypatch):
    monkeypatch.setattr(probe, "require_host_containerd_unchanged", lambda _: {})
    monkeypatch.setattr(probe.Commands, "run", lambda self, cmd, **kw: subprocess.CompletedProcess(cmd, 0, "{}", ""))
    monkeypatch.setattr(Path, "read_text", lambda *_a, **_kw: pytest.fail("backend gate must precede process files"))
    with pytest.raises(RuntimeError, match="image store"):
        probe.daemon_identity(probe.Commands(tmp_path), roles[0])


def test_receipt_checkpoint_is_exclusive_private_and_fsyncs_file_and_directory(tmp_path, monkeypatch):
    fsynced = []
    original = probe.os.fsync
    def fsync(fd):
        fsynced.append(stat.S_IFMT(os.fstat(fd).st_mode))
        original(fd)
    monkeypatch.setattr(probe.os, "fsync", fsync)
    receipt = {"pid": [123, 456], "image": probe.IMAGE_ID}
    probe.checkpoint_receipt(tmp_path, "initial-identity-a.json", receipt)
    path = tmp_path / "initial-identity-a.json"
    assert json.loads(path.read_text()) == receipt
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert fsynced == [stat.S_IFREG, stat.S_IFDIR]
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        probe.checkpoint_receipt(tmp_path, path.name, {"replacement": True})
    assert path.read_bytes() == before
    with pytest.raises(ValueError):
        probe.checkpoint_receipt(tmp_path, "../outside.json", receipt)


def test_slice_resources_apply_to_parent_not_only_daemon(roles):
    cmd = probe.slice_command(roles[0]["slice"], aggregate=False)
    assert "StartTransientUnit" in cmd
    assert ["MemoryMax", "t", str(6 * 1024**3)] == cmd[cmd.index("MemoryMax"):cmd.index("MemoryMax") + 3]
    assert "2000000" in cmd
    assert probe.slice_command(roles[0]["aggregate"], aggregate=True)[-1] == "0"
    daemon = probe.daemon_command(roles[0])
    for value in ("--property=RuntimeMaxSec=1200", "--property=KillMode=control-group", "--property=TimeoutStopSec=30", "--property=Restart=no"):
        assert value in daemon
    assert "--slice=" + roles[0]["slice"] in daemon


def test_only_daemon_service_masks_exact_system_containerd_directory(roles):
    command = probe.daemon_command(roles[0])
    assert [arg for arg in command if "TemporaryFileSystem=" in arg] == [
        "--property=TemporaryFileSystem=/run/containerd:ro "
        "/run/containerd/s:rw,size=16M,nr_inodes=4096,mode=0700,nosuid,nodev,noexec"]
    assert not any("Bind" in arg or "InaccessiblePaths" in arg for arg in command)
    assert "containerd" not in probe.daemon_config(roles[0])


def shim_mountinfo(device="0:11"):
    return (f"4 3 {device} / /run/containerd/s rw,nosuid,nodev,noexec - tmpfs tmpfs "
            "rw,size=16384k,nr_inodes=4096,mode=700\n")


def test_mountinfo_accepts_ro_parent_and_only_bounded_rw_shim_child():
    info = "1 1 8:2 / / rw - ext4 /dev/sda2 rw\n"
    info += r"2 1 0:9 / /a\040b\011c\012d\134e rw - tmpfs tmpfs rw" + "\n"
    info += "3 1 0:10 / /run/containerd ro,nosuid,nodev master:1 - tmpfs tmpfs rw,size=1024k\n"
    info += shim_mountinfo()
    observed = probe.containerd_mask_mount(info)
    assert observed["mountpoint"] == "/run/containerd"
    assert observed["device"] == "0:10"
    assert observed["mount_options"] == ["ro", "nosuid", "nodev"]
    assert observed["super_options"] == ["rw", "size=1024k"]
    assert observed["shim_mount"]["mountpoint"] == "/run/containerd/s"


@pytest.mark.parametrize("old,new", [
    ("size=16384k", "size=32768k"), ("size=16384k", "size=1024k"),
    ("size=16384k,", ""), ("size=16384k", "size=16384k,size=32768k"),
    ("nr_inodes=4096", "nr_inodes=0"), ("nr_inodes=4096,", ""),
    ("mode=700", "mode=755"), ("mode=700", "mode=700,uid=1000"),
    ("mode=700", "mode=700,gid=1000"), ("nosuid,", ""),
    ("nodev,", ""), ("noexec", "exec"), ("rw,nosuid", "ro,nosuid"),
    ("- tmpfs tmpfs rw", "- tmpfs tmpfs ro"), ("4 3", "4 1"),
    ("0:11", "0:10"), ("/run/containerd/s", "/run/containerd/other"),
])
def test_bounded_shim_mount_refuses_changed_contract(old, new):
    parent = "3 1 0:10 / /run/containerd ro - tmpfs tmpfs rw\n"
    with pytest.raises(RuntimeError):
        probe.containerd_mask_mount(parent + shim_mountinfo().replace(old, new))


def test_bounded_shim_mount_refuses_missing_duplicate_or_extra_mount():
    parent = "3 1 0:10 / /run/containerd ro - tmpfs tmpfs rw\n"
    for info in (parent, parent + shim_mountinfo() * 2,
                 parent + shim_mountinfo() + "5 4 0:12 / /run/containerd/s/extra rw - tmpfs tmpfs rw\n"):
        with pytest.raises(RuntimeError):
            probe.containerd_mask_mount(info)


@pytest.mark.parametrize("info", [
    "", "malformed\n", "1 1 0:10 / /run/containerd rw - tmpfs tmpfs ro\n",
    "1 1 0:10 / /run/containerd ro,rw - tmpfs tmpfs rw\n",
    "1 1 0:10 / /run/containerd ro - ext4 /dev/sda2 ro\n",
    "1 1 0:10 /subtree /run/containerd ro - tmpfs tmpfs rw\n",
    "1 1 0:10 / /run/containerd-other ro - tmpfs tmpfs rw\n",
    "1 1 0:10 / /run/containerd ro - tmpfs tmpfs rw\n" * 2,
    "1 1 0:10 / /run/containerd ro - tmpfs tmpfs rw\n2 1 0:11 / /run/containerd/nested rw - tmpfs tmpfs rw\n",
    r"1 1 0:10 / /run/containerd\999 ro - tmpfs tmpfs rw" + "\n",
    "1 1 0:10 / /run/containerd ro - tmpfs tmpfs rw surplus\n",
])
def test_mountinfo_unknown_writable_wrong_or_shadowed_mount_fails_closed(info):
    with pytest.raises(RuntimeError):
        probe.containerd_mask_mount(info)


@pytest.fixture
def mount_observation(tmp_path, monkeypatch):
    proc = tmp_path / "proc"
    identities = {pid: {"pid": [pid, 1000 + pid], "uid": 0} for pid in (100, 101)}
    for pid in (1, os.getpid(), 100, 101):
        (proc / str(pid) / "ns").mkdir(parents=True)
        (proc / str(pid) / "ns/mnt").write_text(str(pid))
    (proc / "101/ns/mnt").unlink()
    (proc / "101/ns/mnt").hardlink_to(proc / "100/ns/mnt")
    for pid in (100, 101):
        directory = proc / str(pid) / "root/run/containerd"
        directory.mkdir(parents=True)
        device = directory.stat().st_dev
        (directory / "s").mkdir(mode=0o700)
        (proc / str(pid) / "mountinfo").write_text(
            f"3 1 {os.major(device)}:{os.minor(device)} / /run/containerd ro - tmpfs tmpfs rw\n"
            + shim_mountinfo(f"{os.major(device + 1)}:{os.minor(device + 1)}"))
    original_lstat = Path.lstat
    def shim_stat(path, *args, **kwargs):
        value = original_lstat(path, *args, **kwargs)
        if path in [proc / str(pid) / "root/run/containerd/s" for pid in (100, 101)]:
            fields = list(value)
            fields[2], fields[4], fields[5] = value.st_dev + 1, 0, 0
            return os.stat_result(fields)
        return value
    monkeypatch.setattr(Path, "lstat", shim_stat)
    monkeypatch.setattr(probe, "process_identity", lambda pid: dict(identities[pid]))
    return proc, identities


def test_private_mount_receipt_binds_daemon_child_host_and_observer(mount_observation):
    proc, identities = mount_observation
    receipt = probe.containerd_mount_receipt(identities[100], identities[101], proc)
    assert receipt["namespaces"]["daemon"] == receipt["namespaces"]["containerd"]
    assert receipt["namespaces"]["daemon"] != receipt["namespaces"]["host"]
    assert receipt["namespaces"]["daemon"] != receipt["namespaces"]["observer"]
    assert receipt["system_socket_absent"] is True


@pytest.mark.parametrize("case", ["missing", "symlink", "mode", "owner", "group", "device", "identity_change"])
def test_private_shim_observation_rejects_unknown_or_changed_directory(mount_observation, monkeypatch, case):
    proc, identities = mount_observation
    shim = proc / "100/root/run/containerd/s"
    if case == "missing":
        shim.rmdir()
    elif case == "symlink":
        shim.rmdir()
        shim.symlink_to("missing")
    elif case == "mode":
        shim.chmod(0o755)
    else:
        original = Path.lstat
        calls = 0
        def altered_stat(path, *args, **kwargs):
            nonlocal calls
            value = original(path, *args, **kwargs)
            if path == shim:
                calls += 1
                fields = list(value)
                if case == "owner":
                    fields[4] = 1000
                elif case == "group":
                    fields[5] = 1000
                elif case == "device":
                    fields[2] += 1
                elif calls > 1:
                    fields[1] += 1
                return os.stat_result(fields)
            return value
        monkeypatch.setattr(Path, "lstat", altered_stat)
    with pytest.raises((RuntimeError, OSError)):
        probe.containerd_mount_receipt(identities[100], identities[101], proc)


@pytest.mark.parametrize("case", ["host_namespace", "observer_namespace", "different_child_namespace",
                                   "socket", "broken_socket_link", "missing_parent", "permission", "io_error",
                                   "wrong_device", "pid_reuse", "namespace_change", "mount_change"])
def test_mount_observation_unknown_or_changed_identity_rejected(mount_observation, monkeypatch, case):
    proc, identities = mount_observation
    target = proc / "100/root/run/containerd/containerd.sock"
    if case in ("host_namespace", "observer_namespace"):
        other = proc / str(1 if case == "host_namespace" else os.getpid()) / "ns/mnt"
        other.unlink()
        other.hardlink_to(proc / "100/ns/mnt")
    elif case == "different_child_namespace":
        (proc / "101/ns/mnt").unlink()
        (proc / "101/ns/mnt").write_text("other")
    elif case == "socket":
        target.write_text("any existing entry must reject")
    elif case == "broken_socket_link":
        target.symlink_to("missing")
    elif case == "missing_parent":
        (target.parent / "s").rmdir()
        target.parent.rmdir()
    elif case in ("permission", "io_error"):
        original = Path.lstat
        def lstat(path, *args, **kwargs):
            if path == target:
                raise PermissionError("denied") if case == "permission" else OSError("I/O error")
            return original(path, *args, **kwargs)
        monkeypatch.setattr(Path, "lstat", lstat)
    elif case == "wrong_device":
        (proc / "100/mountinfo").write_text("3 1 0:999999 / /run/containerd ro - tmpfs tmpfs rw\n")
    else:
        original = Path.lstat
        def change_during_observation(path, *args, **kwargs):
            if path == target:
                if case == "pid_reuse":
                    identities[100] = {**identities[100], "pid": [100, 99999]}
                elif case == "namespace_change":
                    (proc / "100/ns/mnt").unlink()
                    (proc / "100/ns/mnt").write_text("replacement")
                else:
                    (proc / "100/mountinfo").write_text("3 1 0:10 / /run/containerd rw - tmpfs tmpfs rw\n")
            return original(path, *args, **kwargs)
        monkeypatch.setattr(Path, "lstat", change_during_observation)
    with pytest.raises((RuntimeError, OSError)):
        probe.containerd_mount_receipt(dict(identities[100]), identities[101], proc)


@pytest.mark.parametrize("change", ["", "socket", "process", "service", "executable", "unknown_pid", "zero_pid",
                                   "command_error", "permission", "unexpected_process"])
def test_host_containerd_snapshot_binds_socket_actual_process_and_service(tmp_path, monkeypatch, change):
    calls = {"service": 0, "socket": 0, "process": 0, "executable": 0}
    def service(self, cmd, **kwargs):
        assert cmd == ["/usr/bin/systemctl", "show", "containerd.service", "--property=MainPID", "--value"]
        calls["service"] += 1
        if change == "command_error":
            raise RuntimeError("systemctl failed")
        if change in ("unknown_pid", "zero_pid"):
            return subprocess.CompletedProcess(cmd, 0, "" if change == "unknown_pid" else "0", "")
        return subprocess.CompletedProcess(cmd, 0, "432" if change == "service" and calls["service"] > 1 else "123", "")
    def process(pid):
        calls["process"] += 1
        return {"pid": [pid, 2 if change == "process" and calls["process"] > 1 else 1],
                "uid": 1 if change == "unexpected_process" else 0,
                "argv": ["/usr/bin/containerd"], "cgroup": "/system.slice/containerd.service"}
    def read_socket(path):
        calls["socket"] += 1
        if change == "permission":
            raise PermissionError("host socket unreadable")
        return [29, 999 if change == "socket" and calls["socket"] > 1 else 43]
    def executable(path):
        calls["executable"] += 1
        return "/usr/bin/containerd (deleted)" if change == "executable" and calls["executable"] > 1 else "/usr/bin/containerd"
    monkeypatch.setattr(probe.Commands, "run", service)
    monkeypatch.setattr(probe, "process_identity", process)
    monkeypatch.setattr(probe, "read_socket", read_socket)
    monkeypatch.setattr(probe.os, "readlink", executable)
    if change:
        with pytest.raises((RuntimeError, OSError)):
            probe.host_containerd_snapshot(probe.Commands(tmp_path))
    else:
        receipt = probe.host_containerd_snapshot(probe.Commands(tmp_path))
        assert receipt["socket"] == [29, 43]
        assert receipt["process"]["pid"] == [123, 1]
        assert receipt["executable"] == "/usr/bin/containerd"


def test_host_containerd_preservation_requires_known_identical_baseline(tmp_path, monkeypatch):
    commands = probe.Commands(tmp_path)
    monkeypatch.setattr(probe, "host_containerd_snapshot", lambda _: {"pid": [1, 2]})
    with pytest.raises(RuntimeError, match="baseline"):
        probe.require_host_containerd_unchanged(commands)
    commands.host_containerd_baseline = {"pid": [1, 2]}
    assert probe.require_host_containerd_unchanged(commands) == {"pid": [1, 2]}
    commands.host_containerd_baseline = {"pid": [1, 3]}
    with pytest.raises(RuntimeError, match="changed"):
        probe.require_host_containerd_unchanged(commands)


@pytest.mark.parametrize("incumbent", ["absent", "loaded", "file", "dropin", "broken_symlink", "command_failure"])
def test_unit_absence_uses_nonloading_census_and_exact_disk_checks(tmp_path, monkeypatch, incumbent):
    unit = "cmtrial012345abcdef.slice"
    units = tmp_path / "units"
    units.mkdir()
    if incumbent == "dropin":
        (units / (unit + ".d")).mkdir()
    elif incumbent == "broken_symlink":
        (units / unit).symlink_to(units / "missing")
    calls = []
    def fake_run(self, cmd, **kwargs):
        calls.append(cmd)
        assert "show" not in cmd  # show synthesizes implicit slices as loaded
        assert unit not in cmd  # enumerate; unmatched list-unit-files patterns return 1
        if incumbent == "command_failure":
            raise RuntimeError("census failed")
        output = ""
        if cmd[0] == "/usr/bin/systemd-analyze":
            output = str(units) + "\n"
        elif incumbent == "loaded" and cmd[1] == "list-units":
            output = unit + " loaded inactive dead existing\n"
        elif incumbent == "file" and cmd[1] == "list-unit-files":
            output = unit + " static -\n"
        return subprocess.CompletedProcess(cmd, 0, output, "")
    monkeypatch.setattr(probe.Commands, "run", fake_run)
    if incumbent == "absent":
        probe.require_absent_unit(probe.Commands(tmp_path), unit)
        assert [c[1] for c in calls] == ["list-units", "list-unit-files", "unit-paths"]
    else:
        with pytest.raises(RuntimeError):
            probe.require_absent_unit(probe.Commands(tmp_path), unit)


def test_compiler_and_isolation_constants_match_engine_without_importing_it():
    tree = ast.parse((Path(__file__).resolve().parents[2] / "strict_c_pipeline/src/verification/engine.py").read_text())
    klass = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "VerificationEngine")
    values = {}
    for node in klass.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in ("_STD_COMPILE_FLAGS", "_SANITIZER_STATIC_LINK_FLAGS", "_HARDENED_ISOLATION_FLAGS"):
                values[name] = ast.literal_eval(node.value)
    assert probe.COMPILER_FLAGS == values["_STD_COMPILE_FLAGS"] + ["-fanalyzer"] + values["_SANITIZER_STATIC_LINK_FLAGS"]
    assert probe.ISOLATION_FLAGS == values["_HARDENED_ISOLATION_FLAGS"]


def test_execution_keeps_default_parent_and_pid1_behavior(roles):
    cmd = probe.container_command(roles[0], "benign", "run", "/private/app")
    assert "--init" not in cmd and not any(x.startswith("--cgroup-parent") for x in cmd)
    assert "--memory=512m" in cmd and "--pids-limit=128" in cmd and "--cpus=1" in cmd
    assert cmd[-5:] == ["timeout", "-s", "KILL", "5", "/sbx/app"]
    assert probe.IMAGE_ID in cmd and "--pull=never" in cmd


def test_created_sentinel_omits_network_override(roles):
    cmd = probe.container_command(roles[0], "foreign", "sentinel", "/ignored")
    assert "create" in cmd and not any(x.startswith("--network") for x in cmd)
    assert cmd[-1] == "/bin/true"
    assert "--init" not in cmd


@pytest.fixture
def created_sentinel():
    return {"Id": "a" * 64, "Name": "/foreign", "State": {"Status": "created", "Pid": 0},
            "HostConfig": {"Dns": None, "DnsOptions": [], "NetworkMode": "default"},
            "NetworkSettings": {"SandboxID": ""}}


@pytest.mark.parametrize("owner_restart", [False, True])
def test_sentinel_exact_typed_receipt_is_accepted(created_sentinel, owner_restart):
    assert probe.validate_sentinel(created_sentinel, copy.deepcopy(created_sentinel),
                                   owner_restart=owner_restart) == {"changed_fields": []}


def test_sentinel_owner_restart_accepts_only_observed_dns_backfill(created_sentinel):
    after = copy.deepcopy(created_sentinel)
    after["HostConfig"]["Dns"] = []
    before_snapshot, after_snapshot = copy.deepcopy(created_sentinel), copy.deepcopy(after)
    assert probe.validate_sentinel(created_sentinel, after, owner_restart=True) == {
        "changed_fields": ["HostConfig.Dns"]}
    assert created_sentinel == before_snapshot and after == after_snapshot
    with pytest.raises(RuntimeError):
        probe.validate_sentinel(created_sentinel, after)


@pytest.mark.parametrize("mutation", ["reverse", "missing_before", "missing_after", "nonempty",
                                    "false", "empty_object", "tuple", "other_dns", "pid_type",
                                    "state", "identity", "network", "extra_key"])
def test_sentinel_restart_rejects_unobserved_changes(created_sentinel, mutation):
    before, after = copy.deepcopy(created_sentinel), copy.deepcopy(created_sentinel)
    after["HostConfig"]["Dns"] = []
    if mutation == "reverse":
        before["HostConfig"]["Dns"], after["HostConfig"]["Dns"] = [], None
    elif mutation == "missing_before":
        del before["HostConfig"]["Dns"]
    elif mutation == "missing_after":
        del after["HostConfig"]["Dns"]
    elif mutation in ("nonempty", "false", "empty_object", "tuple"):
        after["HostConfig"]["Dns"] = {"nonempty": ["192.0.2.1"], "false": False,
                                         "empty_object": {}, "tuple": ()}[mutation]
    elif mutation == "other_dns":
        after["HostConfig"]["DnsOptions"] = None
    elif mutation == "pid_type":
        after["State"]["Pid"] = False
    elif mutation == "state":
        after["State"]["Status"] = "exited"
    elif mutation == "identity":
        after["Id"] = "b" * 64
    elif mutation == "network":
        after["NetworkSettings"]["SandboxID"] = "changed"
    else:
        after["unexpected"] = None
    with pytest.raises(RuntimeError):
        probe.validate_sentinel(before, after, owner_restart=True)


@pytest.mark.parametrize("owner_restart", [None, 0, 1, "true"])
def test_sentinel_restart_requires_explicit_boolean(created_sentinel, owner_restart):
    with pytest.raises(RuntimeError):
        probe.validate_sentinel(created_sentinel, created_sentinel, owner_restart=owner_restart)


def test_environment_cannot_redirect_docker_or_load_plugins(tmp_path, monkeypatch):
    monkeypatch.setenv("DOCKER_CONTEXT", "malicious")
    monkeypatch.setenv("DOCKER_HOST", "tcp://remote:2375")
    monkeypatch.setenv("DOCKER_TLS_VERIFY", "1")
    env = probe.command_env(tmp_path)
    assert all(key not in env for key in ("DOCKER_CONTEXT", "DOCKER_HOST", "DOCKER_TLS_VERIFY", "DOCKER_CERT_PATH", "LD_PRELOAD"))
    assert env["DOCKER_CONFIG"] == str(tmp_path / "client")


@pytest.mark.parametrize("value", ["system.slice", "../escape", "/cmtrial012345abcdef.slice/cmtrial012345abcdef-b.slice/docker-x.scope"])
def test_cgroup_membership_requires_exact_role_subtree(roles, value):
    with pytest.raises(RuntimeError):
        probe.validate_cgroup(value, roles[0])


def test_cgroup_child_is_accepted_and_parent_config_is_recorded(roles):
    group = roles[0]["cgroup"] + "/docker-abc.scope"
    assert probe.validate_cgroup(group, roles[0]) == group


def test_runner_logs_timeout_and_never_retries_mutating_command(tmp_path, monkeypatch):
    calls = []
    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])
    monkeypatch.setattr(probe.subprocess, "run", fake_run)
    runner = probe.Commands(tmp_path)
    with pytest.raises(subprocess.TimeoutExpired):
        runner.run(["/usr/bin/docker", "load"], timeout=30)
    assert len(calls) == 1
    assert "timeout" in (tmp_path / "commands.jsonl").read_text()


def test_narrow_remove_rejects_wrong_endpoint_identity(roles):
    a, b = roles
    observed = {"Id": "a" * 64, "Name": "/owned", "Config": {"Labels": {"cmodels.role-trial": a["token"]}}}
    assert probe.validate_owned_container(observed, a, "owned", "a" * 64) == "a" * 64
    observed["Config"]["Labels"]["cmodels.role-trial"] = "foreign"
    with pytest.raises(RuntimeError):
        probe.validate_owned_container(observed, b, "owned", "a" * 64)


def test_restart_must_preserve_daemon_id_but_change_process(roles):
    before = {"id": "daemon-a", "pid": [123, 44], "socket": [7, 8]}
    after = {"id": "daemon-a", "pid": [124, 55], "socket": [7, 9]}
    probe.validate_restart(before, after)
    for mutation in ({"id": "other"}, {"pid": before["pid"]}):
        with pytest.raises(RuntimeError):
            probe.validate_restart(before, {**after, **mutation})


def test_plan_is_unprivileged_and_never_executes(monkeypatch, capsys):
    monkeypatch.setattr(probe, "run_trial", lambda *_: pytest.fail("must not execute"))
    assert probe.main([]) == 0
    assert json.loads(capsys.readouterr().out)["production_authority"] is False


@pytest.mark.parametrize("case", ["exact", "untracked", "assume_unchanged"])
def test_executing_source_must_equal_head_blob_even_when_status_clean(tmp_path, case):
    repo = tmp_path / "repo"
    repo.mkdir()
    source = repo / "scripts/audits/probe_ci_role_daemons.py"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"print('committed fixture')\n")
    def git(*args):
        return subprocess.run(["git", "-c", "core.hooksPath=/dev/null", "-C", str(repo), *args],
                              capture_output=True, text=True, check=True).stdout.strip()
    git("init", "-b", "main")
    (repo / "seed").write_text("initial tracked file\n")
    git("add", "seed")
    if case != "untracked":
        git("add", "scripts/audits/probe_ci_role_daemons.py")
    git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-m", "fixture")
    tip = git("rev-parse", "HEAD")
    if case == "assume_unchanged":
        git("update-index", "--assume-unchanged", "scripts/audits/probe_ci_role_daemons.py")
        # Exact bytes: strip()-based comparison would miss this mutation.
        source.write_bytes(source.read_bytes() + b"\n")
    assert git("status", "--porcelain", "--untracked-files=no") == ""
    logs = tmp_path / "logs"
    logs.mkdir()
    if case == "exact":
        probe.require_published_source(probe.Commands(logs), repo, tip, source)
    else:
        with pytest.raises(RuntimeError):
            probe.require_published_source(probe.Commands(logs), repo, tip, source)


def test_execute_refuses_nonisolated_python_before_runtime_mutations(monkeypatch):
    monkeypatch.setattr(probe.sys, "flags", SimpleNamespace(isolated=0))
    monkeypatch.setattr(probe.os, "geteuid", lambda: 0)
    monkeypatch.setattr(probe.socket, "gethostname", lambda: "maple")
    monkeypatch.setattr(probe.tempfile, "mkdtemp", lambda **_: pytest.fail("no runtime mutation before -I check"))
    with pytest.raises(RuntimeError, match="-I"):
        probe.run_trial("a" * 40)


def test_large_output_is_rejected_before_reading_bytes(tmp_path, monkeypatch):
    def fake_run(cmd, **kwargs):
        kwargs["stdout"].write(b"x" * (2 * 1024**2 + 1))
        return subprocess.CompletedProcess(cmd, 0)
    monkeypatch.setattr(probe.subprocess, "run", fake_run)
    monkeypatch.setattr(Path, "read_bytes", lambda _: pytest.fail("oversized output must not enter memory"))
    with pytest.raises(RuntimeError, match="bound"):
        probe.Commands(tmp_path).run(["/usr/bin/true"])


def test_process_scan_ignores_unrelated_kernel_processes(monkeypatch, tmp_path, roles):
    proc = tmp_path / "proc"
    for name in ("1", "2", "100", "101"):
        (proc / name).mkdir(parents=True)
        parent = 100 if name == "101" else 1
        (proc / name / "stat").write_text(f"{name} (name with ) close) S {parent} " + "0 " * 30)
    monkeypatch.setattr(probe, "process_identity", lambda pid: {"pid": [pid, 1], "ppid": 100,
                        "argv": ["containerd", "--config", "/private/config"], "cgroup": roles[0]["cgroup"] + "/daemon", "uid": 0})
    assert probe.managed_children(100, proc)[0]["pid"][0] == 101


def test_resource_validation_reads_actual_role_and_aggregate_limits(tmp_path, roles):
    role = roles[0]
    for group, factor in (("/" + role["aggregate"], 2), (role["cgroup"], 1)):
        path = tmp_path / group.lstrip("/")
        path.mkdir(parents=True, exist_ok=True)
        for name, value in {"memory.max": str(factor * 6 * 1024**3), "memory.swap.max": "0",
                            "pids.max": str(factor * 1024), "cpu.max": f"{factor * 200000} 100000"}.items():
            (path / name).write_text(value)
    assert probe.resource_receipt(role, tmp_path)["role"]["memory.max"] == str(6 * 1024**3)
    (tmp_path / role["cgroup"].lstrip("/") / "cpu.max").write_text("max 100000")
    with pytest.raises(RuntimeError):
        probe.resource_receipt(role, tmp_path)


def test_exact_process_residue_scan_rejects_path_prefix_confusion(tmp_path, roles):
    proc = tmp_path / "proc"
    for pid, path in ((101, roles[0]["config"]), (102, roles[0]["root"] + "-foreign/daemon.json")):
        (proc / str(pid)).mkdir(parents=True)
        (proc / str(pid) / "cmdline").write_bytes(("dockerd\0--config-file=" + path + "\0").encode())
    assert probe.role_process_residue(roles[0], proc) == [101]


def test_non_listening_retained_socket_is_accepted(tmp_path):
    import socket
    path = tmp_path / "stale.sock"
    with socket.socket(socket.AF_UNIX) as sock:
        sock.bind(str(path))
    probe.require_socket_closed(path)
    with socket.socket(socket.AF_UNIX) as sock:
        path.unlink()
        sock.bind(str(path))
        sock.listen(1)
        with pytest.raises(RuntimeError, match="still accepts"):
            probe.require_socket_closed(path)


@pytest.fixture
def trial_simulator(tmp_path, monkeypatch):
    root = tmp_path / "runtime"
    root.mkdir()
    monkeypatch.setattr(probe.os, "geteuid", lambda: 0)
    monkeypatch.setattr(probe.os, "umask", lambda _: 0o22)
    monkeypatch.setattr(probe.socket, "gethostname", lambda: "maple")
    monkeypatch.setattr(probe.sys, "flags", SimpleNamespace(isolated=1))
    monkeypatch.setattr(probe.tempfile, "mkdtemp", lambda **_: str(root))
    baseline = {"id": "original", "pid": [123, 1], "containerd": {"process": {"pid": [99, 1]}, "socket": [29, 43]}}
    monkeypatch.setattr(probe, "preflight", lambda *_: baseline)
    monkeypatch.setattr(probe, "default_snapshot", lambda *_: baseline)
    monkeypatch.setattr(probe, "resource_receipt", lambda *_: {})
    state = {"calls": [], "containers": {}, "restarts": {"a": 0, "b": 0}, "failure": ""}

    def identity(commands, role):
        if state["failure"] == "host_containerd_changed":
            monkeypatch.setattr(probe, "host_containerd_snapshot", lambda _: {"process": {"pid": [999, 2]}})
            probe.require_host_containerd_unchanged(commands)
        if state["failure"] == "namespace_unknown":
            raise PermissionError("namespace socket observation denied")
        generation = state["restarts"][role["role"]]
        return {"id": "daemon-" + role["role"], "pid": [100 + generation, generation], "socket": [1, generation]}
    monkeypatch.setattr(probe, "daemon_identity", identity)
    monkeypatch.setattr(probe, "await_daemon", identity)
    monkeypatch.setattr(probe, "process_identity", lambda pid: {"pid": [pid, 1], "cgroup": state["pidgroups"][pid]})
    state["pidgroups"] = {}

    def fake_run(self, cmd, **kwargs):
        state["calls"].append(cmd)
        stdout, stderr, rc = "", "", 0
        if cmd[0] == "/usr/bin/systemctl":
            if cmd[1] == "show":
                # Real systemd implicitly loads even an absent slice when shown.
                stdout = "loaded" if "--property=LoadState" in cmd else "inactive"
            elif cmd[1] == "restart":
                role = cmd[2].split("-")[1]
                state["restarts"][role] += 1
                if state.get("dns_backfill_at") == role:
                    for entry in state["containers"].values():
                        if "foreign" in entry["Name"]:
                            entry["HostConfig"]["Dns"] = []
        elif cmd[0] == "/usr/bin/systemd-analyze":
            stdout = str(root / "empty-unit-path")
        if cmd[0] == "/usr/bin/docker":
            role = Path(cmd[1].split("unix://")[1]).parent.name
            args = cmd[2:]
            if args[0] == "load" and state["failure"] == "load_timeout":
                raise subprocess.TimeoutExpired(cmd, 240)
            if args[:2] == ["image", "inspect"]:
                if state["failure"] == "image_inspect":
                    raise RuntimeError("approved image lookup failed")
                stdout = probe.IMAGE_ID
            elif args[0] == "run":
                stdout = "13.3.0"
            elif args[0] == "create":
                identifier = f"{len(state['containers']) + len(state['calls']):064x}"
                name = args[args.index("--name") + 1]
                labels = dict(x[len("--label="):].split("=", 1) for x in args if x.startswith("--label="))
                entry = {"Id": identifier, "Name": "/" + name, "Config": {"Labels": labels},
                         "State": {"Status": "created", "Pid": 0, "ExitCode": 0},
                         "HostConfig": {"CgroupParent": "", "Dns": None}, "_args": args}
                state["containers"][(role, identifier)] = entry
                stdout = identifier
            elif args[0] == "inspect":
                entry = state["containers"][(role, args[1])]
                stdout = json.dumps([{k: v for k, v in entry.items() if k != "_args"}])
            elif args[0] == "start":
                entry = state["containers"][(role, args[-1])]
                if "compile" in entry["Name"]:
                    mount = entry["_args"][entry["_args"].index("-v") + 1]
                    (Path(mount.removesuffix(":/src")) / "app").write_text("fixture binary")
                elif "ubsan" in entry["Name"]:
                    rc, stderr = 1, "runtime error: signed integer overflow"
                    entry["State"]["ExitCode"] = 1
                if "overlap" in entry["Name"]:
                    pid = 101 if role == "a" else 102
                    entry["State"]["Pid"] = pid
                    token = entry["Config"]["Labels"]["cmodels.role-trial"]
                    state["pidgroups"][pid] = probe.role_specs(root, token)[0 if role == "a" else 1]["cgroup"] + "/docker.scope"
                else:
                    entry["State"]["Status"] = "exited"
            elif args[0] == "rm":
                del state["containers"][(role, args[-1])]
                if state.get("dns_backfill_at") == "cleanup":
                    for entry in state["containers"].values():
                        if "foreign" in entry["Name"]:
                            entry["HostConfig"]["Dns"] = []
                if state["failure"] == "foreign_changed":
                    for entry in state["containers"].values():
                        if "foreign" in entry["Name"]:
                            entry["State"]["Status"] = "exited"
            elif args[0] == "wait":
                stdout = "0"
            elif args[0] == "ps":
                stdout = "\n".join(identifier for (container_role, identifier) in state["containers"] if role == container_role)
        return subprocess.CompletedProcess(cmd, rc, stdout, stderr)
    monkeypatch.setattr(probe.Commands, "run", fake_run)
    return root, state


@pytest.mark.parametrize("phase", ["a", "b", "cleanup"])
def test_full_trial_dns_backfill_only_at_owner_restart(trial_simulator, phase):
    root, state = trial_simulator
    state["dns_backfill_at"] = phase
    report = probe.run_trial("a" * 40)
    if phase == "b":
        assert report["status"] == "passed_diagnostic_only", report.get("error")
        assert report["sentinel"]["before"]["HostConfig"]["Dns"] is None
        observations = report["sentinel"]["restart_observations"]
        assert [row["restarted_role"] for row in observations] == ["a", "b"]
        assert observations[0]["comparison"] == {"changed_fields": []}
        assert observations[1]["comparison"] == {"changed_fields": ["HostConfig.Dns"]}
        assert observations[1]["after"]["HostConfig"]["Dns"] == []
        assert state["containers"] == {}
    else:
        assert report["status"] == "failed_preserved"
        assert "sentinel" in report["error"]
    assert report["cleanup_errors"] == []
    assert json.loads((root / "report.json").read_text()) == report


@pytest.mark.parametrize("failure", ["", "load_timeout", "foreign_changed", "host_containerd_changed", "namespace_unknown"])
def test_full_mocked_lifecycle_preserves_default_and_failure_evidence(trial_simulator, failure):
    root, state = trial_simulator
    state["failure"] = failure
    report = probe.run_trial("a" * 40)
    assert report["status"] == ("failed_preserved" if failure else "passed_diagnostic_only"), report.get("error")
    assert report["production_authority"] is False
    assert (root / "report.json").exists()
    calls = state["calls"]
    assert all("prune" not in call for call in calls)
    stops = [call[-1] for call in calls if call[:2] == ["/usr/bin/systemctl", "stop"]]
    assert len(stops) == 3 and stops[-1].count("-") == 0
    if failure == "load_timeout":
        assert len([c for c in calls if c[0] == "/usr/bin/docker" and c[2] == "load"]) == 1
    elif failure in ("host_containerd_changed", "namespace_unknown"):
        assert not any(c[0] == "/usr/bin/docker" and c[2] in ("load", "create", "run", "start") for c in calls)
    elif failure == "foreign_changed":
        assert any("foreign" in entry["Name"] for entry in state["containers"].values())
    else:
        assert state["containers"] == {}
        assert state["restarts"] == {"a": 1, "b": 1}


def test_full_mocked_trial_rejects_missing_host_baseline_before_start(trial_simulator, monkeypatch):
    root, state = trial_simulator
    monkeypatch.setattr(probe, "preflight", lambda *_: {"id": "original", "pid": [123, 1]})
    report = probe.run_trial("a" * 40)
    assert report["status"] == "failed_preserved"
    assert "baseline" in report["error"]
    assert not any(c[0] in ("/usr/bin/systemd-run", "/usr/bin/busctl", "/usr/bin/zstd") for c in state["calls"])
    assert (root / "report.json").is_file()


@pytest.mark.parametrize("error", [ValueError("malformed PID"), KeyError("ID"),
                                  json.JSONDecodeError("malformed Docker JSON", "?", 0)])
def test_shutdown_unknown_snapshot_preserves_failed_report(trial_simulator, monkeypatch, error):
    root, state = trial_simulator
    original = probe.default_snapshot
    calls = []
    def snapshot(commands):
        calls.append(commands)
        if len(calls) == 2:  # after full checks and exact-owned shutdown
            raise error
        return original(commands)
    monkeypatch.setattr(probe, "default_snapshot", snapshot)
    report = probe.run_trial("a" * 40)
    assert report["status"] == "failed_preserved"
    assert report["cleanup_errors"] == ["default post-shutdown state unknown: " + str(error)]
    assert state["restarts"] == {"a": 1, "b": 1} and state["containers"] == {}
    assert json.loads((root / "report.json").read_text()) == report
    assert "report.json" in json.loads((root / "evidence-sha256.json").read_text())


@pytest.mark.parametrize("failure", ["load_timeout", "image_inspect", "checkpoint"])
def test_partial_identity_is_durable_before_load_and_later_failure(trial_simulator, monkeypatch, failure):
    root, state = trial_simulator
    state["failure"] = failure
    original = probe.Commands.run
    def run(commands, cmd, **kwargs):
        if cmd[0] == "/usr/bin/docker" and cmd[2] == "load":
            receipt = json.loads((root / "initial-identity-a.json").read_text())
            assert receipt["id"] == "daemon-a"
        return original(commands, cmd, **kwargs)
    monkeypatch.setattr(probe.Commands, "run", run)
    if failure == "checkpoint":
        original_fsync = probe.os.fsync
        def fail_receipt_fsync(fd):
            if os.readlink(f"/proc/self/fd/{fd}") == str(root / "initial-identity-a.json"):
                raise OSError("receipt fsync failed")
            original_fsync(fd)
        monkeypatch.setattr(probe.os, "fsync", fail_receipt_fsync)
    report = probe.run_trial("a" * 40)
    assert report["status"] == "failed_preserved"
    assert report["initial_identities"]["a"]["id"] == "daemon-a"
    assert "b" not in report["initial_identities"]
    loads = [c for c in state["calls"] if c[0] == "/usr/bin/docker" and c[2] == "load"]
    assert len(loads) == (0 if failure == "checkpoint" else 1)
    if failure == "image_inspect":
        assert report["images"]["a"]["load_returncode"] == 0
        assert json.loads((root / "image-load-a.json").read_text())["expected_id"] == probe.IMAGE_ID
        assert "observed_id" not in report["images"]["a"]
    assert json.loads((root / "report.json").read_text()) == report
