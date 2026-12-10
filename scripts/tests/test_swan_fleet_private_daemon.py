"""Private profile refusals; no privileged service or mount fixture is launched."""

from contextlib import ExitStack
from dataclasses import replace
import copy
import hashlib
import json
import os
import sys
from types import SimpleNamespace
from typing import cast

import pytest

import swan_fleet_private_daemon as private
import swan_fleet_docker as docker
from swan_fleet_gate import FleetUnavailable
from swan_fleet_coordinator import Peer
from swan_fleet_identity import ExecutableIdentity, ProcessIdentity
from test_swan_fleet_docker import (
    native_seams, policy as docker_policy, response, sample, server,
)


pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux private daemon prerequisite")
BOOT = "00000000-2e70-4341-8e4e-8b67b2adbaa3"
MASK = ("376 365 0:55 / /run/containerd ro,nodev shared:344 - tmpfs tmpfs "
        "rw,size=39042752k,nr_inodes=409600,mode=755,inode64\n"
        "377 376 0:58 / /run/containerd/s rw,nosuid,nodev,noexec shared:345 - tmpfs tmpfs "
        "rw,size=16384k,nr_inodes=4096,mode=700,inode64\n")


def policy():
    return private.PrivatePolicy(docker_policy(), (BOOT, (5, 21), (5, 22)),
        "/etc/cm-role/daemon.json", "b" * 64, "/run/cm-role/exec",
        "/run/cm-role/docker.pid", "/cm.slice", ("cmodels.role=oracle-a",),
        "/usr/bin/containerd", "c" * 64, "d" * 64, (5, 23))


def config_bytes(p):
    daemon, child = private._profiles(p)
    lines = []
    for key, value in child.items():
        if not isinstance(value, dict):
            lines.append(key + " = " + json.dumps(value))
    for key, value in child.items():
        if isinstance(value, dict):
            lines.append("[" + key + "]")
            lines.extend(name + " = " + json.dumps(item) for name, item in value.items())
    return json.dumps(daemon).encode(), ("\n".join(lines) + "\n").encode()


def pinned(p, daemon, child):
    return replace(p, config_sha256=hashlib.sha256(daemon).hexdigest(),
                   containerd_config_sha256=hashlib.sha256(child).hexdigest())


def test_exact_configuration_and_types():
    p = policy()
    daemon, child = config_bytes(p)
    assert private._validate_configs(pinned(p, daemon, child), daemon, child) is None
    first, second = private._profiles(p)
    assert first["hosts"] == ["unix:///run/cm-role/docker.sock"]
    assert second["grpc"]["address"] == "/run/cm-role/exec/containerd/containerd.sock"
    assert second["state"] == "/run/cm-role/exec/containerd/daemon"
    assert second["root"] == "/var/lib/cm-role/data/containerd/daemon"


@pytest.mark.parametrize("field,value", [
    ("imports", ["/etc/containerd/config.toml"]), ("version", True),
    ("root", "/var/lib/containerd"), ("state", "/run/containerd"),
    ("plugins", {"io.containerd.runtime.v2.task": {"platforms": ["linux/amd64"]}}),
    ("oom_score", False), ("disabled_plugins", []), ("required_plugins", ["evil"]),
    ("extra", "unknown"), ("proxy_plugins", {"foreign": {"address": "/run/foreign"}}),
])
def test_containerd_profile_cannot_expand(field, value):
    p = policy()
    _, expected = private._profiles(p)
    changed = copy.deepcopy(expected)
    changed[field] = value
    assert not private._same(changed, expected)


@pytest.mark.parametrize("old,new", [
    (b"version = 2", b"version = true"),
    (b"imports = []", b'imports = ["/etc/foreign.toml"]'),
    (b'tcp_address = ""', b'tcp_address = "127.0.0.1:1234"'),
    (b"oom_score = 0", b"oom_score = false"),
    (b"uid = 0", b"uid = false"),
    (b"grpc_histogram = false", b"grpc_histogram = 0"),
    (b'format = "text"', b'format = "json"'),
])
def test_rehashed_unapproved_toml_is_rejected(old, new):
    p = policy()
    daemon, child = config_bytes(p)
    assert old in child
    child = child.replace(old, new)
    with pytest.raises(FleetUnavailable):
        private._validate_configs(pinned(p, daemon, child), daemon, child)


@pytest.mark.parametrize("field,value", [
    ("iptables", 0), ("live-restore", True), ("hosts", ["tcp://127.0.0.1:2375"]),
    ("containerd", "/run/containerd/containerd.sock"), ("labels", []),
    ("exec-opts", []), ("cgroup-parent", "/foreign.slice"),
])
def test_rehashed_unapproved_daemon_json_is_rejected(field, value):
    p = policy()
    daemon, child = config_bytes(p)
    changed = json.loads(daemon)
    changed[field] = value
    daemon = json.dumps(changed).encode()
    with pytest.raises(FleetUnavailable):
        private._validate_configs(pinned(p, daemon, child), daemon, child)


@pytest.mark.parametrize("which", ["daemon", "child"])
def test_raw_bytes_not_just_parsed_values(which):
    p = policy()
    daemon, child = config_bytes(p)
    p = pinned(p, daemon, child)
    daemon += b" " if which == "daemon" else b""
    child += b"\n" if which == "child" else b""
    with pytest.raises(FleetUnavailable):
        private._validate_configs(p, daemon, child)


def test_actual_recorded_mount_layout():
    parent, shim = private._mask(MASK.encode())
    assert parent.mount_id == 376 and shim.parent_id == 376
    assert parent.device == "0:55" and shim.device == "0:58"
    # Per-mount read-only is compatible with a writable tmpfs superblock.
    assert "ro" in parent.options and "rw" in parent.super_options


@pytest.mark.parametrize("old,new", [
    ("ro,nodev", "rw,nodev"), ("377 376", "377 365"),
    ("0:58", "0:55"), ("/run/containerd/s", "/run/containerd/other"),
    ("size=16384k", "size=32768k"), ("nr_inodes=4096", "nr_inodes=8192"),
    ("mode=700", "mode=755"), ("nosuid,nodev,noexec", "nodev,noexec"),
    ("nosuid,nodev,noexec", "nosuid,nodev,noexec,exec"),
    ("rw,size=16384k", "rw,uid=1000,size=16384k"),
    ("rw,size=16384k", "rw,mode=700,size=16384k"),
    ("- tmpfs tmpfs", "- ext4 /dev/sda"),
    ("/ /run/containerd ro", "/subdir /run/containerd ro"),
    ("/run/containerd/s", "/run/containerd/../s"),
    ("shared:345", "- shared:345"),
])
def test_mask_refuses_broadened_or_ambiguous_layout(old, new):
    with pytest.raises(FleetUnavailable):
        private._mask(MASK.replace(old, new).encode())


@pytest.mark.parametrize("raw", [b"", b"garbage", MASK.encode() * 2,
    (MASK + "378 377 0:59 / /run/containerd/s/hidden rw - tmpfs tmpfs rw\n").encode()])
def test_mask_requires_complete_unique_layout(raw):
    with pytest.raises(FleetUnavailable):
        private._mask(raw)


@pytest.fixture
def local_metadata(monkeypatch):
    """Only root/ACL policy injected; actual opens, bytes and bindings remain real."""
    monkeypatch.setattr(private, "_metadata", lambda fd, kind, gid=0:
                        private._stamp(os.fstat(fd), kind))


def test_protected_file_rechecks_named_and_held_bytes(tmp_path, local_metadata):
    path = tmp_path / "config"
    path.write_bytes(b"current")
    with ExitStack() as stack:
        binding = private._ProtectedPath(str(path), "file", stack,
                                        digest=hashlib.sha256(b"current").hexdigest())
        assert binding.read() == b"current"
        path.write_bytes(b"changed")
        with pytest.raises(FleetUnavailable):
            binding.check()


def test_protected_file_replacement_is_not_old_descriptor_success(tmp_path, local_metadata):
    path = tmp_path / "config"
    path.write_bytes(b"current")
    with ExitStack() as stack:
        binding = private._ProtectedPath(str(path), "file", stack,
                                        digest=hashlib.sha256(b"current").hexdigest())
        moved = tmp_path / "replacement"
        moved.write_bytes(b"current")
        moved.replace(path)
        with pytest.raises(FleetUnavailable):
            binding.check()


def test_symlink_path_is_not_followed(tmp_path, local_metadata):
    actual = tmp_path / "actual"
    actual.mkdir()
    link = tmp_path / "link"
    link.symlink_to(actual, target_is_directory=True)
    with ExitStack() as stack, pytest.raises((OSError, FleetUnavailable)):
        private._ProtectedPath(str(link), "dir", stack)


def test_directory_child_churn_does_not_replace_directory(tmp_path, local_metadata):
    with ExitStack() as stack:
        binding = private._ProtectedPath(str(tmp_path), "dir", stack)
        (tmp_path / "new-child").mkdir()
        binding.check()
        fd = binding.fd
    with pytest.raises(OSError):
        os.fstat(fd)


def test_absence_only_at_final_component(tmp_path, local_metadata):
    with ExitStack() as stack:
        binding = private._ProtectedPath(str(tmp_path), "dir", stack)
        private._absent(binding)
        (tmp_path / "containerd.sock").symlink_to("missing")
        with pytest.raises(FleetUnavailable):
            private._absent(binding)


def test_no_public_policy_loader_or_cli():
    assert not hasattr(private, "main")
    with pytest.raises(FleetUnavailable):
        private.observe_private_daemon(cast(private.PrivatePolicy, {}))


@pytest.mark.parametrize("field,value", [
    ("exec_root", "/run/containerd"), ("exec_root", "/var/lib/cm-role/data/exec"),
    ("exec_root", "/"), ("exec_root", "/run/../foreign"),
    ("exec_root", "/run/" + "a" * 90), ("config_sha256", "missing"),
    ("containerd_sha256", "F" * 64), ("containerd_config_sha256", ""),
    ("host_context", (BOOT, (5, True), (5, 22))),
    ("host_context", ("another-boot", (5, 21), (5, 22))),
    ("labels", ()), ("labels", ("x", "x")), ("labels", ("x\ny",)),
    ("cgroup_parent", "/foreign.slice"), ("pidfile", "/etc/cm-role/daemon.json"),
])
def test_policy_requires_bounded_reviewed_distinct_identity(field, value):
    with pytest.raises(FleetUnavailable):
        private._policy(replace(policy(), **{field: value}))


def test_policy_accepts_exact_root_profile():
    private._policy(policy())
    assert private._profiles(policy())[0]["group"] == "root"


@pytest.mark.parametrize("gid", [1, 1001, 2**32 - 2])
def test_explicit_role_group_profile(gid):
    p = replace(policy(), docker=replace(docker_policy(), socket_gid=gid))
    private._policy(p)
    daemon, child = config_bytes(p)
    assert json.loads(daemon)["group"] == str(gid)
    assert private._validate_configs(pinned(p, daemon, child), daemon, child) is None
    for endpoint in ("grpc", "debug", "ttrpc"):
        assert private._profiles(p)[1][endpoint]["gid"] == 0
        assert private._profiles(p)[1][endpoint]["uid"] == 0


@pytest.mark.parametrize("gid", [True, False, -1, 2**32 - 1, 2**32, 1001.0, "1001", None])
def test_invalid_group_denied_before_any_connection(monkeypatch, gid):
    def unexpected(*args):
        pytest.fail("invalid role group reached the daemon session")

    monkeypatch.setattr(private, "_DaemonSession", unexpected)
    p = replace(policy(), docker=replace(docker_policy(), socket_gid=gid))
    with pytest.raises(FleetUnavailable):
        private.observe_private_daemon(p)


@pytest.mark.parametrize("group", ["root", "docker", "github-runner-maple-family", "1002",
    "01001", "+1001", " 1001", "1001\n", "", 1001, True, None])
def test_rehashed_role_group_override_is_denied(group):
    p = replace(policy(), docker=replace(docker_policy(), socket_gid=1001))
    daemon, child = config_bytes(p)
    changed = json.loads(daemon)
    changed["group"] = group
    daemon = json.dumps(changed).encode()
    with pytest.raises(FleetUnavailable):
        private._validate_configs(pinned(p, daemon, child), daemon, child)


@pytest.mark.parametrize("endpoint", ["grpc", "debug", "ttrpc"])
@pytest.mark.parametrize("field", ["gid", "uid"])
def test_role_group_never_extends_to_containerd(endpoint, field):
    p = replace(policy(), docker=replace(docker_policy(), socket_gid=1001))
    daemon, child = config_bytes(p)
    section = b"[" + endpoint.encode() + b"]\n"
    before, rest = child.split(section, 1)
    owned, separator, after = rest.partition(b"\n[")
    expected = field.encode() + b" = 0"
    assert expected in owned
    child = before + section + owned.replace(expected, field.encode() + b" = 1001") + separator + after
    with pytest.raises(FleetUnavailable):
        private._validate_configs(pinned(p, daemon, child), daemon, child)


@pytest.mark.parametrize("which", ["daemon", "child"])
def test_configuration_size_bound(which):
    p = policy()
    daemon, child = config_bytes(p)
    if which == "daemon":
        daemon += b" " * private._FILE_BYTES
    else:
        child += b"\n" * private._FILE_BYTES
    with pytest.raises(FleetUnavailable):
        private._validate_configs(pinned(p, daemon, child), daemon, child)


def test_mount_byte_and_row_bounds(monkeypatch):
    monkeypatch.setattr(private, "_MOUNT_BYTES", len(MASK) - 1)
    with pytest.raises(FleetUnavailable):
        private._mask(MASK.encode())
    monkeypatch.setattr(private, "_MOUNT_BYTES", len(MASK))
    monkeypatch.setattr(private, "_MOUNT_ROWS", 1)
    with pytest.raises(FleetUnavailable):
        private._mask(MASK.encode())


def test_exact_profile_does_not_confuse_false_with_zero():
    for actual, expected in ((False, 0), (True, 1), (0.0, 0), ({"x": False}, {"x": 0}),
                             ([True], [1]), ([0], []), ({"extra": ""}, {})):
        assert not private._same(actual, expected)


def test_absence_permission_failure_is_not_empty(tmp_path, local_metadata, monkeypatch):
    with ExitStack() as stack:
        binding = private._ProtectedPath(str(tmp_path), "dir", stack)
        real_stat = os.stat

        def denied(path, *args, **kwargs):
            if path == "containerd.sock":
                raise PermissionError("visibility lost")
            return real_stat(path, *args, **kwargs)

        monkeypatch.setattr(private.os, "stat", denied)
        with pytest.raises(PermissionError):
            private._absent(binding)


def test_file_byte_bound_even_with_injected_root_metadata(tmp_path, local_metadata):
    path = tmp_path / "oversized"
    path.write_bytes(b"x" * (private._FILE_BYTES + 1))
    with ExitStack() as stack:
        binding = private._ProtectedPath(str(path), "file", stack)
        with pytest.raises(FleetUnavailable):
            binding.read()


def test_process_view_native_descriptors_and_wrong_context():
    # Native ordinary process view only. The explicit private namespace relation
    # is injected by choosing a distinct expected host mount ID, not host proof.
    with ExitStack() as stack:
        proc = os.open("/proc", private._FLAGS | os.O_DIRECTORY)
        stack.callback(os.close, proc)
        context = private._validate_proc(proc)
        with pytest.raises(FleetUnavailable):
            private._ProcessView(os.getpid(), proc, stack, context)
        fixture_context = (context[0], (context[1][0], context[1][1] + 1), context[2])
        view = private._ProcessView(os.getpid(), proc, stack, fixture_context)
        view.check()
        assert view.read("cmdline", 65536).endswith(b"\0")
        assert view.read("mountinfo", private._MOUNT_BYTES)
        fds = [view.fd, view.root, *(entry[1] for entry in view.namespaces)]
    for fd in fds:
        with pytest.raises(OSError):
            os.fstat(fd)


def child_guard():
    p = policy()
    guard = object.__new__(private._PrivateGuard)
    parent = ProcessIdentity(101, 1, 33, (0, 0, 0, 0), (0, 0, 0, 0), p.docker.cgroup,
                             ExecutableIdentity(p.docker.executable, 1, 2, 3, 4, 5))
    child = replace(parent, pid=102, ppid=101, starttime=34,
                    executable=replace(parent.executable, path=p.containerd_executable))
    probe = SimpleNamespace(value=child, alive=True, pid=102, inode=(7, 8))
    probe.process = lambda pid: probe.value
    probe.pidfd_alive = lambda fd: probe.alive
    probe.pidfd_pid = lambda fd: probe.pid
    probe.pidfd_identity = lambda fd: probe.inode
    guard.policy, guard.parent = p, parent
    guard.child, guard.child_pidfd = None, None
    guard.session = cast(docker._DaemonSession, SimpleNamespace(identity=SimpleNamespace(probe=probe)))
    return guard, probe, Peer(pid=102, uid=0, gid=0, pidfd=44)


@pytest.mark.parametrize("field,value", [
    ("pid", 103), ("ppid", 1), ("starttime", 35), ("uids", (0, 1, 0, 0)),
    ("gids", (0, 1, 0, 0)), ("cgroup", "/foreign.slice/foreign.service"),
])
def test_original_child_cannot_change(field, value):
    guard, probe, peer = child_guard()
    guard._child_check(peer)
    probe.value = replace(probe.value, **{field: value})
    with pytest.raises(FleetUnavailable):
        guard._child_check(peer)


@pytest.mark.parametrize("field,value", [("alive", False), ("alive", 1),
    ("pid", 103), ("inode", (7, 9))])
def test_original_child_pidfd_cannot_be_reacquired(field, value):
    guard, probe, peer = child_guard()
    guard._child_check(peer)
    setattr(probe, field, value)
    with pytest.raises(FleetUnavailable):
        guard._child_check(peer)


def test_child_digest_is_actual_executable_prerequisite(monkeypatch):
    guard, probe, peer = child_guard()
    monkeypatch.setattr(private, "_daemon_digest", lambda pid, expected: "c" * 64)
    guard._child_check(peer, digest=True)
    monkeypatch.setattr(private, "_daemon_digest", lambda pid, expected: "wrong")
    with pytest.raises(FleetUnavailable):
        guard._child_check(peer, digest=True)


@pytest.mark.parametrize("gid", [0, 1001])
@pytest.mark.parametrize("fail", [False, True])
def test_private_check_keeps_actual_api_peer_fds_until_final_boundary(
        tmp_path, native_seams, monkeypatch, gid, fail):
    """Real API connections/pidfds; private root/mount acceptance is explicitly injected."""
    checks = []

    class Guard:
        def __init__(self, p, session, stack):
            self.session = session
            self.parent = session.identity.original[0]
            self.child = replace(session.identity.original[0], pid=102, ppid=os.getpid())
            self.views = [SimpleNamespace(namespace=(5, 99))]
            self.original_mounts = private._mask(MASK.encode())
            self.runtime = SimpleNamespace(result=lambda: private.Census((), (), ()))
            assert len(session.identity.peers) == 4
            for peer in session.identity.peers:
                os.fstat(peer.pidfd)

        def check(self):
            checks.append(len(self.session.identity.peers))
            for peer in self.session.identity.peers:
                os.fstat(peer.pidfd)
            if fail:
                raise FleetUnavailable("late private state changed")

    monkeypatch.setattr(private, "_PrivateGuard", Guard)
    # This fixture isolates retained API/private-boundary behavior. The actual
    # placement observer and its mandatory call are tested separately.
    monkeypatch.setattr(private, "PlacementGuard", lambda *args: SimpleNamespace(finish=lambda: ()))
    monkeypatch.setattr(private, "SubtreeGuard", lambda *args, **kwargs:
        SimpleNamespace(finish=lambda: None))
    with server(tmp_path, [response(value) for value in sample() * 2]) as (path, requests):
        p = replace(policy(), docker=replace(docker_policy(path), socket_gid=gid))
        if fail:
            with pytest.raises(FleetUnavailable):
                private.observe_private_daemon(p)
        else:
            observed = private.observe_private_daemon(p)
            assert observed.authority == "private_config_mount_observation_not_readiness"
            assert observed.docker.containers == ()
    assert checks == ([8] if fail else [8, 8]) and len(requests) == 8
    for peer in native_seams[1]:
        with pytest.raises(OSError):
            os.fstat(peer.pidfd)


def test_held_api_session_cannot_finish_without_two_samples(tmp_path, native_seams):
    with server(tmp_path, [response(value) for value in sample()]) as (path, _requests):
        with ExitStack() as stack:
            session = docker._DaemonSession(docker_policy(path), stack, docker.time.monotonic() + 5)
            with pytest.raises(FleetUnavailable):
                session.finish()
            session.sample()
            with pytest.raises(FleetUnavailable):
                session.finish()


@pytest.fixture
def private_check_seams(monkeypatch):
    """Injected root/kernel profile; actual check ordering and byte/mount parsers."""
    guard, probe, peer = child_guard()
    daemon, child = config_bytes(guard.policy)
    guard.policy = pinned(guard.policy, daemon, child)
    p = guard.policy
    session_checks = []
    guard.session.check = lambda: session_checks.append("parent-live")
    guard.session.deadline = docker.time.monotonic() + 5
    guard._child_check(peer)
    guard.peers = [peer]
    guard.dockerd_peers = ()
    guard.proc = 71
    directory = p.exec_root + "/containerd"
    guard.paths = cast(dict[str, private._ProtectedPath], {
        p.config: SimpleNamespace(check=lambda: None, read=lambda: daemon),
        directory + "/containerd.toml": SimpleNamespace(check=lambda: None, read=lambda: child),
    })
    guard.visible = []
    commands = [b"\0".join(os.fsencode(arg) for arg in args) + b"\0" for args in (
        [p.docker.executable, "--config-file=" + p.config],
        ["containerd", "--config", directory + "/containerd.toml"])]
    views = [SimpleNamespace(raw=MASK.encode(), command=command) for command in commands]
    for view in views:
        view.check = lambda: None
        view.read = lambda name, limit, v=view: v.raw if name == "mountinfo" else v.command
    guard.views = cast(list[private._ProcessView], views)
    masks = (SimpleNamespace(identity=(55, 1)), SimpleNamespace(identity=(58, 1)))
    guard.masks = [masks, masks]
    guard.original_mounts = None
    guard.runtime = cast(private.RuntimeCensus, SimpleNamespace(check=lambda: None))
    monkeypatch.setattr(private, "_validate_proc", lambda fd: p.host_context)
    monkeypatch.setattr(private, "_daemon_digest", lambda pid, expected: "c" * 64)
    monkeypatch.setattr(private, "_bind_mount", lambda binding, mount: None)
    monkeypatch.setattr(private, "_absent", lambda binding: None)
    return guard, probe, views, session_checks


def test_complete_private_check_is_not_success_callback(private_check_seams):
    guard, probe, views, checks = private_check_seams
    guard.check()
    assert guard.original_mounts == private._mask(MASK.encode())
    assert checks == ["parent-live", "parent-live"]
    guard.check()
    assert len(checks) == 4


@pytest.mark.parametrize("drift", ["host", "parent", "child", "bytes", "view", "mount",
    "command", "config-path", "absence", "mount-binding", "namespace"])
def test_late_private_changes_fail_closed(private_check_seams, monkeypatch, drift):
    guard, probe, views, _checks = private_check_seams
    guard.check()

    def unavailable(*args):
        raise FleetUnavailable("late drift")

    if drift == "host":
        monkeypatch.setattr(private, "_validate_proc", lambda fd: ("new", (5, 21), (5, 22)))
    elif drift == "parent":
        guard.session.check = unavailable
    elif drift == "child":
        probe.alive = False
    elif drift == "bytes":
        guard.paths[guard.policy.config].read = lambda: b"{}"
    elif drift == "view":
        views[1].raw = MASK.replace("shared:345", "shared:346").encode()
    elif drift == "mount":
        for view in views:
            view.raw = MASK.replace("shared:345", "shared:346").encode()
    elif drift == "command":
        views[1].command += b"--config\0/foreign\0"
    elif drift == "config-path":
        guard.paths[guard.policy.config].check = unavailable
    elif drift == "absence":
        monkeypatch.setattr(private, "_absent", unavailable)
    elif drift == "mount-binding":
        monkeypatch.setattr(private, "_bind_mount", unavailable)
    else:
        views[1].check = unavailable
    with pytest.raises(FleetUnavailable):
        guard.check()


@pytest.mark.parametrize("drift", [None, "device", "uid", "gid", "mode", "mount"])
def test_actual_directory_mount_binding(tmp_path, monkeypatch, drift):
    info = SimpleNamespace(st_dev=os.makedev(0, 58), st_uid=0, st_gid=0, st_mode=0o40700)
    if drift in {"uid", "gid"}:
        setattr(info, "st_" + drift, 1000)
    elif drift == "device":
        info.st_dev = os.makedev(0, 59)
    elif drift == "mode":
        info.st_mode = 0o40755
    mount = private._mask(MASK.encode())[1]
    binding = cast(private._ProtectedPath, SimpleNamespace(fd=71, check=lambda: None))
    # Inject only kernel stat/mount values; do not mutate any actual mount.
    with monkeypatch.context() as patch:
        patch.setattr(private.os, "fstat", lambda fd: info)
        patch.setattr(private, "_mount_id", lambda fd: 378 if drift == "mount" else 377)
        if drift is None:
            private._bind_mount(binding, mount)
        else:
            with pytest.raises(FleetUnavailable):
                private._bind_mount(binding, mount)

def internal_policy():
    return replace(policy(), libnetwork_socket="/run/cm-role/exec/libnetwork/40022b2e533f.sock")


def test_reviewed_internal_listener_pair_is_exact():
    p = internal_policy()
    assert private._policy(p) is None
    assert private._dockerd_listener_paths(p) == (
        p.docker.socket, p.exec_root + "/metrics.sock", p.libnetwork_socket)
    assert private._profiles(p) == private._profiles(policy())


def test_unselected_internal_profile_retains_exact_legacy_denial():
    assert private._dockerd_listener_paths(policy()) == (policy().docker.socket,)


@pytest.mark.parametrize("value", [
    None, False, 0, [], (), "/run/cm-role/exec/libnetwork/*.sock",
    "/run/cm-role/exec/libnetwork/40022B2E533F.sock",
    "/run/cm-role/exec/libnetwork/40022b2e533.sock",
    "/run/cm-role/exec/libnetwork/40022b2e533ff.sock",
    "/run/cm-role/exec/libnetwork/../40022b2e533f.sock",
    "/run/foreign/exec/libnetwork/40022b2e533f.sock",
    "/run/cm-role/exec/libnetwork/nested/40022b2e533f.sock",
    "/run/cm-role/exec/metrics.sock", "/run/cm-role/docker.sock",
    "/run/cm-role/exec/libnetwork/40022b2e533f.sock\n",
])
def test_internal_listener_pin_refuses_ambiguous_or_foreign_value(value):
    p = replace(policy(), libnetwork_socket=value)
    with pytest.raises(FleetUnavailable):
        private._policy(p)


@pytest.mark.parametrize("version", ["28.0.0", "29.1.4", "30.0.0"])
def test_internal_listener_profile_requires_reviewed_moby_version(version):
    p = internal_policy()
    with pytest.raises(FleetUnavailable):
        private._policy(replace(p, docker=replace(p.docker, engine_version=version)))


def test_internal_path_cannot_alias_external_api():
    p = internal_policy()
    with pytest.raises(FleetUnavailable):
        private._policy(replace(p, docker=replace(p.docker, socket=p.exec_root + "/metrics.sock")))


def test_new_expected_inventory_still_rejects_extra_missing_or_wrong_kind():
    import socket
    import swan_fleet_daemon_census as census
    paths = private._dockerd_listener_paths(internal_policy())
    actual = tuple(census.Endpoint(1, i + 1, i + 10, socket.AF_UNIX,
                   socket.SOCK_STREAM, 0, os.fsencode(path), True)
                   for i, path in enumerate(paths))
    assert census._require_endpoints(actual, paths) is None
    bad = [
        actual[:-1], actual + (replace(actual[0], inode=99, address=b"/run/extra"),),
        (replace(actual[0], kind=socket.SOCK_DGRAM), *actual[1:]),
        (replace(actual[0], family=socket.AF_INET), *actual[1:]),
        (replace(actual[0], accepting=False), *actual[1:]),
        (actual[0], actual[1], replace(actual[2], address=b"/run/other.sock")),
    ]
    for endpoints in bad:
        with pytest.raises(FleetUnavailable):
            census._require_endpoints(tuple(endpoints), paths)
    with pytest.raises(FleetUnavailable):
        census._require_endpoints(actual, (paths[0],))


@pytest.mark.parametrize("fail_peer", [0, 1, 2])
def test_internal_connections_retain_native_peers_and_close_on_failure(tmp_path, fail_peer):
    """Real Unix sockets/pidfds, with explicit injected privileged identity check."""
    import socket
    import time
    paths = (str(tmp_path / "metrics.sock"), str(tmp_path / "network.sock"))
    calls = []
    descriptors = []
    def check(peer):
        descriptors.append(peer.pidfd)
        os.fstat(peer.pidfd)
        assert peer.pid == os.getpid()
        calls.append(peer)
        if len(calls) == fail_peer:
            raise FleetUnavailable("fixture peer identity mismatch")
    identity = SimpleNamespace(original=object(), check=check)
    session = SimpleNamespace(identity=identity, deadline=time.monotonic() + 5)
    before = len(os.listdir("/proc/self/fd"))
    with ExitStack() as servers:
        for path in paths:
            listener = servers.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM))
            listener.bind(path)
            listener.listen(2)
        with ExitStack() as held:
            if fail_peer:
                with pytest.raises(FleetUnavailable, match="fixture peer"):
                    private._retain_dockerd_peers(paths, session, held)
            else:
                peers = private._retain_dockerd_peers(paths, session, held)
                assert len(peers) == 2
                for peer in peers:
                    os.fstat(peer.pidfd)
        for fd in descriptors:
            with pytest.raises(OSError):
                os.fstat(fd)
    assert len(os.listdir("/proc/self/fd")) == before


def test_internal_connections_never_enroll_initial_daemon(tmp_path):
    import time
    session = SimpleNamespace(identity=SimpleNamespace(original=None),
                              deadline=time.monotonic() + 5)
    with ExitStack() as stack, pytest.raises(FleetUnavailable, match="original"):
        private._retain_dockerd_peers((str(tmp_path / "absent"),), session, stack)


def test_internal_connections_share_original_deadline(tmp_path):
    import time
    session = SimpleNamespace(identity=SimpleNamespace(original=object()),
                              deadline=time.monotonic() - 1)
    with ExitStack() as stack, pytest.raises(FleetUnavailable):
        private._retain_dockerd_peers((str(tmp_path / "absent"),), session, stack)

@pytest.mark.parametrize("fail_at", [0, 1, 2])
def test_internal_peers_rechecked_around_runtime_census(private_check_seams, fail_at):
    guard, _probe, _views, _checks = private_check_seams
    peer = Peer(pid=101, uid=0, gid=0, pidfd=77)
    guard.dockerd_peers = (peer,)
    order = []
    def identity_check(actual):
        assert actual is peer
        order.append("peer")
        if order.count("peer") == fail_at:
            raise FleetUnavailable("internal peer changed")
    guard.session.identity.check = identity_check
    guard.runtime.check = lambda: order.append("runtime")
    if fail_at:
        with pytest.raises(FleetUnavailable, match="internal peer changed"):
            guard.check()
    else:
        guard.check()
    assert order == (["peer"] if fail_at == 1 else ["peer", "runtime", "peer"])


def test_constructor_wires_reviewed_pair_into_protected_views_and_strict_census(monkeypatch):
    """Assembly wiring with explicit root/path/process/socket seams, not native acceptance."""
    from contextlib import contextmanager
    p = internal_policy()
    parent = SimpleNamespace(pid=101)
    peer = Peer(pid=101, uid=0, gid=0, pidfd=44)
    checks, protected, captured = [], [], []
    identity = SimpleNamespace(original=(parent,), peers=[peer], check=lambda value: checks.append(value))
    session = SimpleNamespace(identity=identity, check=lambda: None,
                              deadline=docker.time.monotonic() + 5)
    class Binding:
        def __init__(self, path, kind, stack, *, digest=None, gid=0, root_fd=None):
            protected.append((path, kind, gid, root_fd))
            self.kind, self.digest, self.identity = kind, digest, (1, 2, 3, 0, gid)
        def check(self):
            pass
    class Connection:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def settimeout(self, value):
            assert value > 0
        def connect(self, path):
            self.path = path
    @contextmanager
    def socket_peer(connection):
        yield peer if connection.path in private._dockerd_listener_paths(p)[1:] else replace(peer, pid=102)
    def child_check(self, child_peer, **kwargs):
        assert child_peer.pid == 102
        self.child = SimpleNamespace(pid=102)
    def runtime(*args):
        captured.append(args[3])
        return SimpleNamespace()
    monkeypatch.setattr(private, "_validate_proc", lambda fd: p.host_context)
    monkeypatch.setattr(private, "_ProtectedPath", Binding)
    monkeypatch.setattr(private, "_ProcessView", lambda pid, *args: SimpleNamespace(root=71, namespace=(5, 99)))
    monkeypatch.setattr(private.socket, "socket", lambda *args: Connection())
    monkeypatch.setattr(private, "socket_peer", socket_peer)
    monkeypatch.setattr(private._PrivateGuard, "_child_check", child_check)
    monkeypatch.setattr(private._PrivateGuard, "check", lambda self: None)
    monkeypatch.setattr(private, "RuntimeCensus", runtime)
    with ExitStack() as stack:
        guard = private._PrivateGuard(p, session, stack)
        assert guard.dockerd_peers == (peer, peer)
        assert checks == [peer, peer]
        assert captured == [(private._dockerd_listener_paths(p), (
            p.exec_root + "/containerd/containerd.sock",
            p.exec_root + "/containerd/containerd-debug.sock",
            p.exec_root + "/containerd/containerd.sock.ttrpc"))]
        for path in private._dockerd_listener_paths(p)[1:]:
            assert protected.count((path, "socket", 0, None)) == 1
            assert protected.count((path, "socket", 0, 71)) == 2


def test_private_check_hashes_shared_child_once_per_boundary(private_check_seams, monkeypatch):
    guard, probe, views, checks = private_check_seams
    guard.peers = [Peer(pid=102, uid=0, gid=0, pidfd=fd) for fd in (44, 45, 46)]
    hashes = []
    monkeypatch.setattr(private, "_daemon_digest",
                        lambda pid, expected: hashes.append((pid, expected)) or "c" * 64)
    guard.check()
    assert len(hashes) == 1
    guard.check()
    assert len(hashes) == 2  # A new boundary must rehash; no cross-check cache.


def test_private_check_rejects_child_change_after_shared_hash(private_check_seams, monkeypatch):
    guard, probe, views, checks = private_check_seams
    guard.peers = [Peer(pid=102, uid=0, gid=0, pidfd=fd) for fd in (44, 45, 46)]
    def digest(pid, expected):
        probe.value = replace(probe.value, starttime=probe.value.starttime + 1)
        return "c" * 64
    monkeypatch.setattr(private, "_daemon_digest", digest)
    with pytest.raises(FleetUnavailable):
        guard.check()


def test_composed_private_deadline_is_fixed_and_expires(monkeypatch):
    import swan_fleet_account_census as account
    clock = [100.0]
    monkeypatch.setattr(private.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(private, "_policy", lambda p: None)
    monkeypatch.setattr(private, "_subtree_baseline", lambda *args: None)
    deadlines = []
    def session(p, stack, deadline):
        deadlines.append(deadline)
        assert deadline == 110.0
        clock[0] = 109.9
        assert 0 < private._remaining(deadline) < 0.11
        clock[0] = 110.01
        private._remaining(deadline)
        pytest.fail("expired deadline admitted")
    monkeypatch.setattr(private, "_DaemonSession", session)
    with pytest.raises(FleetUnavailable, match="deadline expired"):
        private.observe_private_daemon(policy())
    assert deadlines == [110.0]
    assert docker._SECONDS == account._SECONDS == 5.0
