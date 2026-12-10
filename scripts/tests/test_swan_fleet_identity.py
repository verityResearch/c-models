"""Kernel identity binding tests; injected topology is not a host deployment."""

from collections import Counter
from dataclasses import replace
import hashlib
import builtins
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

import swan_fleet_identity as module
from swan_fleet_identity import (
    ExecutableIdentity, IdentityUnavailable, LinuxIdentityProbe, ProcessIdentity,
    RoleIdentity, ServiceIdentity, authenticate_peer, parse_proc_stat,
)


ROLE = RoleIdentity("oracle-a", 1234, "runner-a.service", "/runner.slice/a.service",
                    "/opt/runner-a/bin/Runner.Worker", "a" * 64)
EXE = ExecutableIdentity(ROLE.worker_executable, 1, 200, 4096, 100, 100)
SHELL = replace(EXE, path="/usr/bin/bash", ino=201)
LISTENER = replace(EXE, path="/opt/runner-a/bin/Runner.Listener", ino=202)
SERVICE = ServiceIdentity(ROLE.unit, "loaded", "active", ROLE.cgroup, "b" * 32, 10)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux pidfd identity")
def test_pidfd_metadata_uses_the_calling_threads_descriptor_table(monkeypatch):
    probe = LinuxIdentityProbe()
    fd = probe.open_pidfd(os.getpid())
    links, infos = [], []
    original_link, original_open = os.readlink, builtins.open

    def readlink(path, *args, **kwargs):
        links.append(path)
        return original_link(path, *args, **kwargs)

    def open_file(path, *args, **kwargs):
        infos.append(path)
        return original_open(path, *args, **kwargs)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(os, "readlink", readlink)
            patch.setattr(builtins, "open", open_file)
            assert probe.pidfd_pid(fd) == os.getpid()
        assert links == [f"/proc/thread-self/fd/{fd}"]
        assert infos == [f"/proc/thread-self/fdinfo/{fd}"]
    finally:
        probe.close_pidfd(fd)


def process(pid, ppid, exe=SHELL):
    return ProcessIdentity(pid, ppid, pid * 100, (ROLE.uid,) * 4, (4000,) * 4,
                           ROLE.cgroup, exe)


class FakeProbe:
    def __init__(self):
        self.processes = {30: process(30, 20), 20: process(20, 10, EXE),
                          10: process(10, 1, LISTENER)}
        self.service_state = SERVICE
        self.boot = "00000000-a278-42f7-8da0-34d92e3aebcc"
        self.digest = ROLE.worker_sha256
        self.fds = {7: 30}
        self.dead = set()
        self.closed = []
        self.calls = Counter()
        self.mutate = lambda name, count: None

    def tick(self, name):
        self.calls[name] += 1
        self.mutate(name, self.calls[name])

    def process(self, pid):
        self.tick(f"process:{pid}")
        if pid not in self.processes:
            raise ProcessLookupError(pid)
        return self.processes[pid]

    def service(self, unit):
        assert unit == ROLE.unit
        self.tick("service")
        return self.service_state

    def boot_id(self):
        self.tick("boot")
        return self.boot

    def worker_digest(self, pid, expected):
        assert pid == 20 and expected == EXE
        self.tick("digest")
        return self.digest

    def open_pidfd(self, pid):
        self.tick("open")
        fd = max(self.fds) + 1
        self.fds[fd] = pid
        return fd

    def duplicate_pidfd(self, fd):
        return self.open_pidfd(self.fds[fd])

    def pidfd_pid(self, fd):
        self.tick("fd_pid")
        return self.fds[fd]

    def pidfd_identity(self, fd):
        return (1, self.fds[fd] + 10000)

    def pidfd_alive(self, fd):
        self.tick("alive")
        return self.fds[fd] not in self.dead

    def close_pidfd(self, fd):
        self.closed.append(fd)
        del self.fds[fd]


def authenticate(probe):
    return authenticate_peer(30, ROLE.uid, 4000, ROLE, peer_pidfd=7, probe=probe)


def test_authentication_holds_chain_until_admission_then_only_worker():
    probe = FakeProbe()
    identity = authenticate(probe)
    assert identity.role == ROLE
    assert (identity.pid, identity.starttime) == (20, 2000)
    assert identity.boot_id == probe.boot
    assert identity.invocation_id == SERVICE.invocation_id
    assert Counter(probe.fds.values()) == Counter([30, 30, 20, 10])
    assert identity.admission_processes() == tuple(probe.processes[pid] for pid in (30, 20, 10))
    identity.finish_admission()
    assert probe.fds == {7: 30, identity.pidfd: 20}
    with pytest.raises(IdentityUnavailable, match="admission"):
        identity.admission_processes()
    with pytest.raises(IdentityUnavailable, match="admission"):
        identity.finish_admission()
    assert identity.is_alive()
    probe.dead.add(20)
    assert not identity.is_alive()
    identity.close()
    identity.close()
    assert probe.fds == {7: 30}
    with pytest.raises(IdentityUnavailable, match="closed"):
        identity.is_alive()


@pytest.mark.parametrize("field,value", [
    ("uids", (ROLE.uid, 0, ROLE.uid, ROLE.uid)),
    ("cgroup", ROLE.cgroup + "-forged"),
    ("cgroup", ROLE.cgroup + "/child"),
    ("executable", replace(EXE, path="/tmp/Runner.Worker")),
])
def test_rejects_untrusted_worker_identity(field, value):
    probe = FakeProbe()
    probe.processes[20] = replace(probe.processes[20], **{field: value})
    with pytest.raises(IdentityUnavailable):
        authenticate(probe)
    assert probe.fds == {7: 30}


@pytest.mark.parametrize("pid,field,value", [
    (30, "uids", (42,) * 4), (30, "gids", (42,) * 4),
    (30, "ppid", 30), (20, "ppid", 30),
    (10, "executable", EXE),
])
def test_forged_peer_cycles_and_ambiguous_worker_reject(pid, field, value):
    probe = FakeProbe()
    probe.processes[pid] = replace(probe.processes[pid], **{field: value})
    with pytest.raises(IdentityUnavailable):
        authenticate(probe)
    assert probe.fds == {7: 30}


@pytest.mark.parametrize("field,value", [
    ("load_state", "not-found"), ("active_state", "inactive"),
    ("cgroup", "/different.service"), ("invocation_id", "bad"),
    ("main_pid", 999), ("unit", "other.service"),
])
def test_rejects_missing_or_wrong_service(field, value):
    probe = FakeProbe()
    probe.service_state = replace(SERVICE, **{field: value})
    with pytest.raises(IdentityUnavailable):
        authenticate(probe)
    assert probe.fds == {7: 30}


def test_digest_pin_rejects_replacement_at_exact_configured_path():
    probe = FakeProbe()
    probe.digest = "f" * 64
    with pytest.raises(IdentityUnavailable, match="digest"):
        authenticate(probe)
    assert probe.fds == {7: 30}


@pytest.mark.parametrize("change", ["starttime", "parent", "uid", "cgroup", "inode",
                                    "invocation", "boot", "peer_dead", "worker_dead"])
def test_acquisition_rechecks_identity_and_closes_fds_on_race(change):
    probe = FakeProbe()

    def mutate(name, count):
        if name != "digest":
            return
        if change == "starttime":
            probe.processes[20] = replace(probe.processes[20], starttime=9999)
        elif change == "parent":
            probe.processes[30] = replace(probe.processes[30], ppid=10)
        elif change == "uid":
            probe.processes[20] = replace(probe.processes[20], uids=(42,) * 4)
        elif change == "cgroup":
            probe.processes[20] = replace(probe.processes[20], cgroup="/elsewhere")
        elif change == "inode":
            probe.processes[20] = replace(probe.processes[20], executable=replace(EXE, ino=999))
        elif change == "invocation":
            probe.service_state = replace(SERVICE, invocation_id="c" * 32)
        elif change == "boot":
            probe.boot = "00000000-f54c-4be2-8173-f293971b7609"
        else:
            probe.dead.add(30 if change == "peer_dead" else 20)

    probe.mutate = mutate
    with pytest.raises(IdentityUnavailable):
        authenticate(probe)
    assert probe.fds == {7: 30}


@pytest.mark.parametrize("change", ["starttime", "invocation", "unreadable"])
def test_live_identity_drift_is_unknown_not_successful_completion(change):
    probe = FakeProbe()
    identity = authenticate(probe)
    try:
        if change == "starttime":
            probe.processes[20] = replace(probe.processes[20], starttime=4000)
        elif change == "invocation":
            probe.service_state = replace(SERVICE, invocation_id="c" * 32)
        else:
            def unreadable(name, count):
                if name.startswith("process:"):
                    raise PermissionError("unreadable proc")
            probe.mutate = unreadable
        with pytest.raises(IdentityUnavailable):
            identity.is_alive()
    finally:
        identity.close()


def test_peer_pidfd_must_identify_kernel_peer():
    probe = FakeProbe()
    probe.fds[7] = 99
    with pytest.raises(IdentityUnavailable, match="pidfd"):
        authenticate(probe)
    assert probe.fds == {7: 99}


@pytest.mark.parametrize("pid,uid,gid", [(True, 1234, 4000), (30, True, 4000),
                                       (30, 1234, -1), (30, 42, 4000)])
def test_invalid_kernel_credentials_reject(pid, uid, gid):
    probe = FakeProbe()
    with pytest.raises(IdentityUnavailable):
        authenticate_peer(pid, uid, gid, ROLE, peer_pidfd=7, probe=probe)
    assert probe.fds == {7: 30}


def stat_line(comm="normal", pid=42, ppid=20, starttime=12345, state="S"):
    return f"{pid} ({comm}) {state} {ppid} " + "0 " * 17 + f"{starttime} 0 0\n"


def test_proc_stat_parser_handles_spaces_parentheses_and_newlines_in_comm():
    assert parse_proc_stat(stat_line("fake ) 0 9 ( worker\nname"), 42) == (20, 12345)


@pytest.mark.parametrize("raw", ["", "42 (bad)", stat_line(pid=43),
                                 stat_line(starttime=0), stat_line(state="Z"),
                                 stat_line(ppid=-1), stat_line(state="X")])
def test_proc_stat_parser_fails_closed(raw):
    with pytest.raises(IdentityUnavailable):
        parse_proc_stat(raw, 42)


@pytest.mark.skipif(sys.platform != "linux" or not hasattr(os, "pidfd_open"),
                    reason="Linux procfs/pidfd is authoritative for this component")
def test_real_proc_snapshot_digest_and_pidfd_lifetime():
    probe = LinuxIdentityProbe()
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    fd = probe.open_pidfd(child.pid)
    try:
        snapshot = probe.process(child.pid)
        assert snapshot.pid == child.pid and snapshot.ppid == os.getpid()
        assert snapshot.uids == (os.getuid(),) * 4
        assert snapshot.starttime > 0
        assert probe.pidfd_pid(fd) == child.pid
        assert probe.pidfd_alive(fd)
        expected = hashlib.sha256(Path(f"/proc/{child.pid}/exe").read_bytes()).hexdigest()
        assert probe.worker_digest(child.pid, snapshot.executable) == expected
        assert not os.get_inheritable(fd)
        child.terminate()
        child.wait(timeout=5)
        assert not probe.pidfd_alive(fd)
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)
        probe.close_pidfd(fd)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux procfs only")
def test_regular_descriptor_is_not_a_peer_pidfd():
    probe = LinuxIdentityProbe()
    with open("/dev/null", "rb") as stream:
        with pytest.raises(IdentityUnavailable, match="pidfd"):
            probe.pidfd_pid(stream.fileno())
        with pytest.raises(IdentityUnavailable, match="pidfd"):
            probe.pidfd_alive(stream.fileno())


def test_recycled_dead_pidfd_is_not_proof_of_original_worker_exit():
    probe = FakeProbe()
    identity = authenticate(probe)
    try:
        probe.fds[identity.pidfd] = 99
        probe.dead.add(99)
        with pytest.raises(IdentityUnavailable, match="descriptor"):
            identity.is_alive()
    finally:
        identity.close()


@pytest.mark.parametrize("field,value", [
    ("uid", True), ("uid", 0), ("unit", "--all.service"),
    ("cgroup", "/"), ("cgroup", "/runner/../escape"),
    ("cgroup", "//runner/a"), ("worker_executable", "/tmp/pretend-worker"),
    ("worker_sha256", ""), ("worker_sha256", "A" * 64),
])
def test_invalid_root_config_cannot_open_descriptors(field, value):
    probe = FakeProbe()
    with pytest.raises(IdentityUnavailable):
        authenticate_peer(30, ROLE.uid, 4000, replace(ROLE, **{field: value}),
                          peer_pidfd=7, probe=probe)
    assert probe.calls["open"] == 0


def test_ancestor_walk_is_bounded(monkeypatch):
    probe = FakeProbe()
    monkeypatch.setattr(module, "MAX_ANCESTORS", 2)
    with pytest.raises(IdentityUnavailable, match="bound"):
        authenticate(probe)
    assert probe.fds == {7: 30}


@pytest.mark.parametrize("operation", ["process:30", "service", "boot", "digest", "fd_pid", "alive", "open"])
def test_unavailable_probe_fails_closed_without_descriptor_leak(operation):
    probe = FakeProbe()

    def fail(name, count):
        if name == operation:
            raise PermissionError("injected unreadable identity")

    probe.mutate = fail
    with pytest.raises(IdentityUnavailable):
        authenticate(probe)
    assert probe.fds == {7: 30}


def test_peer_close_failure_during_handoff_preserves_worker_until_shutdown():
    probe = FakeProbe()
    identity = authenticate(probe)
    original = probe.close_pidfd

    def fail_peer_close(fd):
        pid = probe.fds[fd]
        original(fd)
        if pid == 30:
            raise OSError("close failed after descriptor release")

    probe.close_pidfd = fail_peer_close
    with pytest.raises(IdentityUnavailable):
        identity.finish_admission()
    assert probe.fds == {7: 30, identity.pidfd: 20}
    with pytest.raises(IdentityUnavailable, match="admission"):
        identity.finish_admission()
    identity.close()
    assert probe.fds == {7: 30}


@pytest.mark.parametrize("change", ["peer_exit", "ancestor_exit", "parent", "uid", "gid",
                                    "cgroup", "starttime", "executable", "invocation",
                                    "boot", "descriptor", "unreadable"])
def test_admission_handoff_rejects_changed_original_chain(change):
    probe = FakeProbe()
    identity = authenticate(probe)
    try:
        if change == "peer_exit":
            probe.dead.add(30)
        elif change == "ancestor_exit":
            probe.dead.add(10)
        elif change == "invocation":
            probe.service_state = replace(SERVICE, invocation_id="c" * 32)
        elif change == "boot":
            probe.boot = "00000000-f54c-4be2-8173-f293971b7609"
        elif change == "descriptor":
            descriptor = next(fd for fd, pid in probe.fds.items() if pid == 10)
            probe.fds[descriptor] = 99
        elif change == "unreadable":
            def fail(name, count):
                if name == "process:10":
                    raise PermissionError("ancestor unavailable")
            probe.mutate = fail
        else:
            field, value = {
                "parent": ("ppid", 10), "uid": ("uids", (7,) * 4),
                "gid": ("gids", (7,) * 4), "cgroup": ("cgroup", "/other.service"),
                "starttime": ("starttime", 999),
                "executable": ("executable", replace(SHELL, ino=900)),
            }[change]
            probe.processes[30] = replace(probe.processes[30], **{field: value})
        with pytest.raises(IdentityUnavailable):
            identity.admission_processes()
        with pytest.raises(IdentityUnavailable):
            identity.finish_admission()
        assert identity.pidfd in probe.fds
    finally:
        identity.close()
    assert probe.fds == {7: 30}


def test_chain_includes_persistent_shell_node_listener_without_accepting_uid_census():
    probe = FakeProbe()
    probe.processes[10] = process(10, 1)
    probe.processes[15] = process(15, 10, replace(SHELL, path="/opt/runner-a/externals/node20/bin/node"))
    probe.processes[17] = process(17, 15, LISTENER)
    probe.processes[20] = process(20, 17, EXE)
    probe.processes[99] = process(99, 1)  # A same-account orphan is not chain evidence.
    with authenticate(probe) as identity:
        assert tuple(item.pid for item in identity.admission_processes()) == (30, 20, 17, 15, 10)
        assert 99 not in probe.fds.values()
        identity.finish_admission()
        assert probe.fds == {7: 30, identity.pidfd: 20}
        probe.dead.add(30)  # Normal hook exit cannot release or invalidate the Worker lease.
        assert identity.is_alive()
    assert probe.fds == {7: 30}


def test_identical_peer_and_worker_share_one_owned_chain_descriptor():
    probe = FakeProbe()
    probe.fds[7] = 20
    with authenticate_peer(20, ROLE.uid, 4000, ROLE, peer_pidfd=7, probe=probe) as identity:
        assert Counter(probe.fds.values()) == Counter([20, 20, 10])
        assert tuple(item.pid for item in identity.admission_processes()) == (20, 10)
        identity.finish_admission()
        assert probe.fds == {7: 20, identity.pidfd: 20}
    assert probe.fds == {7: 20}


def test_ancestor_pidfd_acquisition_failure_closes_every_acquired_descriptor():
    probe = FakeProbe()
    original = probe.open_pidfd

    def fail(pid):
        if pid == 10:
            raise PermissionError("cannot bind service ancestor")
        return original(pid)

    probe.open_pidfd = fail
    with pytest.raises(IdentityUnavailable):
        authenticate(probe)
    assert probe.fds == {7: 30}


def test_shutdown_before_handoff_closes_all_ancestors_once():
    probe = FakeProbe()
    identity = authenticate(probe)
    owned = set(probe.fds) - {7}
    identity.close()
    identity.close()
    assert Counter(probe.closed) == Counter(owned)
    assert probe.fds == {7: 30}
    with pytest.raises(IdentityUnavailable):
        identity.admission_processes()


@pytest.mark.parametrize("stage", ["acquire", "handoff"])
def test_changed_ancestor_after_topology_read_is_rechecked(stage):
    probe = FakeProbe()
    identity = authenticate(probe) if stage == "handoff" else None
    previous = probe.calls["process:10"]

    def mutate(name, count):
        # The held-chain check observes the main process before topology's
        # second visit. A subsequent change must not escape the final check.
        if name == "process:10" and count == previous + 2:
            probe.processes[30] = replace(probe.processes[30], starttime=99999)

    probe.mutate = mutate
    try:
        with pytest.raises(IdentityUnavailable):
            authenticate(probe) if identity is None else identity.finish_admission()
    finally:
        if identity is not None:
            identity.close()
    assert probe.fds == {7: 30}


def test_ancestor_descriptor_inspection_failure_does_not_leak_new_fd():
    probe = FakeProbe()
    original = probe.pidfd_identity

    def fail(fd):
        if probe.fds[fd] == 10:
            raise OSError("new ancestor pidfd unreadable")
        return original(fd)

    probe.pidfd_identity = fail
    with pytest.raises(IdentityUnavailable):
        authenticate(probe)
    assert probe.fds == {7: 30}


def test_all_owned_descriptors_get_cleanup_attempt_even_when_first_close_fails():
    probe = FakeProbe()
    probe.digest = "f" * 64
    original = probe.close_pidfd

    def fail_worker_close(fd):
        pid = probe.fds[fd]
        original(fd)
        if pid == 20:
            raise OSError("close failed after descriptor release")

    probe.close_pidfd = fail_worker_close
    with pytest.raises(IdentityUnavailable):
        authenticate(probe)
    assert probe.fds == {7: 30}


@pytest.mark.parametrize("raw", ["Uid:\t1 2 3\nGid:\t4 4 4 4\n",
                                 "Uid:\t1 1 1 1\nUid:\t1 1 1 1\nGid:\t4 4 4 4\n",
                                 "Uid:\t1 1 x 1\nGid:\t4 4 4 4\n", "Name: x\n"])
def test_proc_credentials_parser_rejects_malformed_and_duplicate_fields(raw):
    with pytest.raises(IdentityUnavailable):
        module._status_ids(raw)


@pytest.mark.parametrize("raw", ["", "1:cpu:/runner\n", "0::/a\n0::/b\n",
                                 "0::/a/../b\n", "0:://runner\n"])
def test_cgroup_parser_rejects_malformed_hybrid_and_unsafe_paths(raw):
    with pytest.raises(IdentityUnavailable):
        module._cgroup(raw)


def systemd_output():
    return (f"Id={ROLE.unit}\nLoadState=loaded\nActiveState=active\n"
            f"ControlGroup={ROLE.cgroup}\nInvocationID={'b' * 32}\nMainPID=10\n")


@pytest.mark.parametrize("change", ["missing", "duplicate", "unknown", "failure", "timeout", "bad_pid"])
def test_systemd_read_failure_is_not_admissible(monkeypatch, change):
    output = systemd_output()
    if change == "missing":
        output = output.replace("MainPID=10\n", "")
    elif change == "duplicate":
        output += "MainPID=10\n"
    elif change == "unknown":
        output += "Unexpected=hello\n"
    elif change == "bad_pid":
        output = output.replace("MainPID=10", "MainPID=-1")

    def query(command, **kwargs):
        assert command[:4] == ["/usr/bin/systemctl", "show", ROLE.unit, "--no-pager"]
        assert kwargs["timeout"] == 5 and kwargs["env"]["LC_ALL"] == "C"
        if change == "timeout":
            raise subprocess.TimeoutExpired(command, 5)
        return SimpleNamespace(returncode=int(change == "failure"), stdout=output)

    monkeypatch.setattr(module.subprocess, "run", query)
    probe = FakeProbe()
    probe.service = LinuxIdentityProbe().service
    with pytest.raises(IdentityUnavailable):
        authenticate(probe)
    assert probe.fds == {7: 30}


@pytest.mark.skipif(sys.platform != "linux", reason="Linux procfs only")
@pytest.mark.parametrize("fault", ["changed_before", "changed_after", "oversized", "read_error"])
def test_real_held_executable_digest_checks_mutation_size_and_read_errors(monkeypatch, fault):
    probe = LinuxIdentityProbe()
    expected = probe.process(os.getpid()).executable
    original_fstat = module.os.fstat
    original_read = module.os.read
    calls = 0
    if fault == "changed_before":
        expected = replace(expected, ino=expected.ino + 1)
    elif fault == "oversized":
        monkeypatch.setattr(module, "MAX_EXECUTABLE_BYTES", 1)
    elif fault == "changed_after":
        def changed_fstat(fd):
            nonlocal calls
            calls += 1
            actual = original_fstat(fd)
            if calls < 2:
                return actual
            return SimpleNamespace(st_mode=actual.st_mode, st_dev=actual.st_dev,
                                   st_ino=actual.st_ino, st_size=actual.st_size,
                                   st_mtime_ns=actual.st_mtime_ns + 1,
                                   st_ctime_ns=actual.st_ctime_ns)
        monkeypatch.setattr(module.os, "fstat", changed_fstat)
    else:
        def fail_read(fd, amount):
            raise OSError("injected digest read error")
        monkeypatch.setattr(module.os, "read", fail_read)
    try:
        with pytest.raises((IdentityUnavailable, OSError)):
            probe.worker_digest(os.getpid(), expected)
    finally:
        monkeypatch.setattr(module.os, "read", original_read)


def test_proc_read_bound(monkeypatch):
    monkeypatch.setattr(module.os, "read", lambda fd, amount: b"x" * amount)
    with pytest.raises(IdentityUnavailable, match="bound"):
        module._read_fd(123, limit=10)


def test_kernel_root_cgroup_is_readable_but_not_eligible_role_configuration():
    assert module._cgroup("0::/\n") == "/"
    with pytest.raises(IdentityUnavailable):
        module._validate_role(replace(ROLE, cgroup="/"))


@pytest.mark.skipif(sys.platform != "linux" or not hasattr(os, "pidfd_open")
                    or os.getuid() == 0, reason="Linux unprivileged identity fixture")
def test_real_process_authentication_and_worker_exit_with_only_service_injected(tmp_path):
    """Trusted C fixture; real exe/proc/hash/pidfds, no systemd unit mutation."""
    probe = LinuxIdentityProbe()
    parent = probe.process(os.getpid())
    if parent.cgroup == "/":
        pytest.skip("test process is outside a non-root service cgroup")
    worker_path = tmp_path / "Runner.Worker"
    # A renamed multicall executable may dispatch by its executable path,
    # ignoring argv[0]. Compile only this fixed, trusted, self-expiring fixture.
    subprocess.run(
        ["/usr/bin/gcc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-pedantic",
         "-x", "c", "-", "-o", str(worker_path)],
        input=b"#include <unistd.h>\nint main(void) { alarm(30); for (;;) pause(); }\n",
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, timeout=15,
    )
    worker_path.chmod(0o700)
    digest = hashlib.sha256(worker_path.read_bytes()).hexdigest()
    role = RoleIdentity("fixture", os.getuid(), "fixture.service", parent.cgroup,
                        str(worker_path), digest)
    service = ServiceIdentity(role.unit, "loaded", "active", role.cgroup, "b" * 32, os.getpid())
    probe.service = lambda unit: service
    child = subprocess.Popen([str(worker_path)])
    peer_fd = None
    try:
        peer_fd = probe.open_pidfd(child.pid)
        # cmdline may be empty while exec is publishing the new argument area.
        # Wait only for that transition; death, a wrong argv or timeout rejects.
        ready_deadline = time.monotonic() + 5
        poller = select.poll()
        poller.register(peer_fd, select.POLLIN)
        while not (actual_cmdline := Path(f"/proc/{child.pid}/cmdline").read_bytes()):
            assert probe.pidfd_alive(peer_fd), "worker fixture exited before publishing argv"
            assert time.monotonic() < ready_deadline, "worker fixture argv readiness timed out"
            poller.poll(10)
        assert actual_cmdline == os.fsencode(worker_path) + b"\0"
        with authenticate_peer(child.pid, os.getuid(), os.getegid(), role,
                               peer_pidfd=peer_fd, probe=probe) as worker:
            assert worker.pid == child.pid
            assert worker.pidfd != peer_fd
            assert worker.is_alive()
            assert not os.get_inheritable(worker.pidfd)
            assert probe.pidfd_alive(peer_fd)  # Caller descriptor remains owned.
            assert tuple(item.pid for item in worker.admission_processes()) == (child.pid, os.getpid())
            worker.finish_admission()
            assert worker.is_alive()
            child.terminate()
            child.wait(timeout=5)
            assert not worker.is_alive()
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)
        if peer_fd is not None:
            probe.close_pidfd(peer_fd)


@pytest.mark.skipif(sys.platform != "linux" or not hasattr(os, "pidfd_open")
                    or os.getuid() == 0, reason="Linux unprivileged hook lifetime fixture")
def test_real_hook_exit_after_handoff_does_not_end_worker_identity(tmp_path):
    """Fixed trusted C Worker owns/reaps a pipe-driven shell hook; no service changes."""
    probe = LinuxIdentityProbe()
    parent = probe.process(os.getpid())
    if parent.cgroup == "/":
        pytest.skip("test process is outside a non-root service cgroup")
    worker_path = tmp_path / "Runner.Worker"
    subprocess.run(
        ["/usr/bin/gcc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-pedantic",
         "-x", "c", "-", "-o", str(worker_path)],
        input=b"""#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
int main(void) {
    alarm(30);
    int input[2];
    if (pipe(input)) return 4;
    pid_t hook = fork();
    if (hook < 0) return 2;
    if (!hook) {
        close(input[1]);
        if (dup2(input[0], STDIN_FILENO) < 0) _exit(126);
        close(input[0]);
        execl("/bin/sh", "sh", "-c", "read -r token", (char *)0); _exit(127);
    }
    close(input[0]);
    printf("%ld\\n", (long)hook); fflush(stdout);
    int command = getchar();
    if (write(input[1], "done\\n", 5) != 5) return 5;
    close(input[1]);
    int status = 0;
    if (waitpid(hook, &status, 0) != hook || !WIFEXITED(status) || WEXITSTATUS(status)) return 3;
    puts("hook-exited"); fflush(stdout);
    if (command == 'h') (void)getchar();
    return 0;
}
""",
        capture_output=True, check=True, timeout=15,
    )
    role = RoleIdentity("fixture", os.getuid(), "fixture.service", parent.cgroup,
                        str(worker_path), hashlib.sha256(worker_path.read_bytes()).hexdigest())
    service = ServiceIdentity(role.unit, "loaded", "active", role.cgroup, "b" * 32, os.getpid())
    probe.service = lambda unit: service
    child = subprocess.Popen([str(worker_path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    peer_fd = None
    try:
        assert select.select([child.stdout], [], [], 5)[0], "hook PID not published"
        hook_pid = int(child.stdout.readline())
        peer_fd = probe.open_pidfd(hook_pid)
        deadline = time.monotonic() + 5
        poller = select.poll()
        poller.register(peer_fd, select.POLLIN)
        while probe.process(hook_pid).executable.path != str(Path("/bin/sh").resolve()):
            assert probe.pidfd_alive(peer_fd) and time.monotonic() < deadline
            poller.poll(10)
        with authenticate_peer(hook_pid, os.getuid(), os.getegid(), role,
                               peer_pidfd=peer_fd, probe=probe) as identity:
            records = identity.admission_processes()
            assert tuple(item.pid for item in records) == (hook_pid, child.pid, os.getpid())
            ancestor_fds = [held.fd for held in identity._admission_chain if held.fd != identity.pidfd]
            assert all(not os.get_inheritable(fd) for fd in ancestor_fds)
            identity.finish_admission()
            for fd in ancestor_fds:
                with pytest.raises(OSError):
                    os.fstat(fd)
            assert probe.pidfd_alive(peer_fd) and identity.is_alive()
            child.stdin.write(b"h")
            child.stdin.flush()
            assert select.select([child.stdout], [], [], 5)[0], "hook exit not published"
            assert child.stdout.readline() == b"hook-exited\n"
            assert not probe.pidfd_alive(peer_fd)
            assert identity.is_alive()  # Hook exit is not job completion.
            child.stdin.close()
            assert child.wait(timeout=5) == 0
            assert not identity.is_alive()
    finally:
        if peer_fd is not None and probe.pidfd_alive(peer_fd):
            try:
                signal.pidfd_send_signal(peer_fd, signal.SIGTERM)
            except ProcessLookupError:
                pass
        if not child.stdin.closed:
            child.stdin.close()  # EOF instructs the fixture to reap its own hook.
        if child.poll() is None:
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=5)
        child.stdout.close()
        if peer_fd is not None:
            probe.close_pidfd(peer_fd)
