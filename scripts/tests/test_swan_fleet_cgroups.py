"""Retained scope identity and kernel population are prerequisites, not admission."""

import os
import sys
from types import SimpleNamespace
from typing import cast

import pytest

from test_swan_fleet_coordinator import InjectedDefaultDaemonGuard

import swan_fleet_cgroups as groups
from swan_fleet_gate import FleetBusy, FleetUnavailable
from swan_fleet_gate import FleetGate
from swan_fleet_coordinator import FleetCoordinator, Peer, Readiness, ResourceReadiness
from test_swan_fleet_coordinator import InjectedHostActivityGuard


_real_validate_mount = groups._validate_mount
_real_mount_id = groups._mount_id


pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux cgroup-v2 guard")


@pytest.fixture
def scope(tmp_path, monkeypatch):
    root = tmp_path / "cgroup"
    leaf = root / "fleet.slice/job.scope"
    leaf.mkdir(parents=True)
    (leaf / "cgroup.type").write_bytes(b"domain\n")
    (leaf / "cgroup.events").write_bytes(b"populated 0\nfrozen 0\n")
    for directory in (root, leaf.parent, leaf):
        directory.chmod(0o755)
    for file in (leaf / "cgroup.type", leaf / "cgroup.events"):
        file.chmod(0o644)
    monkeypatch.setattr(groups, "_ROOT", root)
    monkeypatch.setattr(groups, "_mount_id", lambda fd: 7)
    monkeypatch.setattr(groups, "_validate_mount", lambda fd: None)
    monkeypatch.setattr(groups, "_context", lambda: ("boot", (1, 2), (1, 3)))
    def stat_fd(fd):
        # Only ownership of synthetic files is injected; all actual mode,
        # inode, link and pathname checks are retained. /tmp is not a host
        # policy acceptance fixture.
        info = os.fstat(fd)
        return os.stat_result((*info[:4], 0, 0, *info[6:]))

    # Production never offers a public metadata/owner override.
    monkeypatch.setattr(groups, "_stat", stat_fd)
    monkeypatch.setattr(groups, "_open_anchor", lambda: os.open(root,
        os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW))
    return leaf


def open_guard():
    return groups.CgroupPopulationGuard("/fleet.slice/job.scope")


def test_empty_scope_observation_and_close_preserve_files(scope):
    with open_guard() as guard:
        result = guard.observe()
        assert result.cgroup == "/fleet.slice/job.scope"
        assert result.first == result.last == groups.Population(False, False)
        assert result.identity.mount_id == 7
        guard.require_empty()
        descriptors = tuple(guard._descriptors)
        assert all(not os.get_inheritable(fd) for fd in descriptors)
    assert (scope / "cgroup.events").read_bytes() == b"populated 0\nfrozen 0\n"
    for fd in descriptors:
        with pytest.raises(OSError):
            os.fstat(fd)
    guard.close()
    with pytest.raises(FleetUnavailable, match="closed"):
        guard.observe()


@pytest.mark.parametrize("raw", [b"populated 1\nfrozen 0\n", b"populated 0\nfrozen 1\n"])
def test_live_descendants_or_frozen_scope_deny_empty(scope, raw):
    (scope / "cgroup.events").write_bytes(raw)
    # No cgroup.procs file: an empty/filtered PID list is not the authority.
    with open_guard() as guard, pytest.raises(FleetBusy):
        guard.require_empty()


@pytest.mark.parametrize("raw", [b"", b"populated 0\n", b"populated 2\nfrozen 0\n",
    b"populated false\nfrozen 0\n", b"populated 0\nfrozen 0\nextra 0\n",
    b"populated 0\npopulated 0\nfrozen 0\n", b"populated 0\nfrozen 0",
    b"populated 00\nfrozen 0\n", b"populated 0\nfrozen 0\n\n", b"\xff\n",
    b" " * 4097])
def test_bad_events_never_become_idle(scope, raw):
    (scope / "cgroup.events").write_bytes(raw)
    with open_guard() as guard, pytest.raises(FleetUnavailable):
        guard.require_empty()


@pytest.mark.parametrize("raw", [b"threaded\n", b"domain threaded\n",
    b"domain (invalid)\n", b"domain", b"domain\nextra\n", b"x" * 4097])
def test_unsupported_type_refused(scope, raw):
    (scope / "cgroup.type").write_bytes(raw)
    with open_guard() as guard, pytest.raises(FleetUnavailable):
        guard.observe()


@pytest.mark.parametrize("path", ["/", "", "relative", "//fleet", "/fleet/",
    "/fleet/../job", "/fleet/./job", "/fleet//job", "/fleet\n", "/f\x00x",
    "/" + "/".join(["part"] * 33), "/" + "a" * 4096, None, True])
def test_noncanonical_or_unbounded_path_refused_before_open(scope, monkeypatch, path):
    monkeypatch.setattr(groups, "_open_anchor", lambda: pytest.fail("opened invalid path"))
    with pytest.raises(FleetUnavailable):
        groups.CgroupPopulationGuard(path)


@pytest.mark.parametrize("name", ["cgroup.events", "cgroup.type"])
@pytest.mark.parametrize("replacement", ["missing", "file", "symlink", "fifo"])
def test_replaced_or_missing_kernel_file_is_not_idle(scope, name, replacement):
    with open_guard() as guard:
        file = scope / name
        payload = file.read_bytes()
        file.unlink()
        if replacement == "file":
            file.write_bytes(payload)
        elif replacement == "symlink":
            file.symlink_to(scope / "elsewhere")
        elif replacement == "fifo":
            os.mkfifo(file)
        with pytest.raises(FleetUnavailable):
            guard.require_empty()


def test_replaced_parent_rejected_even_with_held_empty_files(scope):
    with open_guard() as guard:
        parent = scope.parent
        parent.rename(parent.with_name("saved.slice"))
        scope.mkdir(parents=True)
        with pytest.raises(FleetUnavailable):
            guard.require_empty()


@pytest.mark.parametrize("target", ["scope", "parent", "events", "type"])
def test_writable_metadata_change_is_rejected(scope, target):
    file = {"scope": scope, "parent": scope.parent, "events": scope / "cgroup.events",
            "type": scope / "cgroup.type"}[target]
    with open_guard() as guard:
        file.chmod(0o777 if file.is_dir() else 0o666)
        with pytest.raises(FleetUnavailable):
            guard.require_empty()


def test_context_change_refused(scope, monkeypatch):
    with open_guard() as guard:
        monkeypatch.setattr(groups, "_context", lambda: ("new-boot", (1, 2), (1, 3)))
        with pytest.raises(FleetUnavailable):
            guard.require_empty()


def test_mount_change_refused(scope, monkeypatch):
    with open_guard() as guard:
        monkeypatch.setattr(groups, "_mount_id", lambda fd: 8)
        with pytest.raises(FleetUnavailable):
            guard.require_empty()


def test_late_population_denies_cleanup(scope, monkeypatch):
    with open_guard() as guard:
        original = groups._read
        reads = 0

        def read(fd, limit=4096):
            nonlocal reads
            value = original(fd, limit)
            if fd == guard._events:
                reads += 1
                if reads == 1:
                    (scope / "cgroup.events").write_bytes(b"populated 1\nfrozen 0\n")
            return value

        monkeypatch.setattr(groups, "_read", read)
        with pytest.raises(FleetBusy):
            guard.require_empty()


def test_failure_during_open_closes_every_descriptor(scope, monkeypatch):
    (scope / "cgroup.events").unlink()
    before = set(os.listdir("/proc/self/fd"))
    with pytest.raises(FleetUnavailable):
        open_guard()
    assert set(os.listdir("/proc/self/fd")) == before


@pytest.mark.parametrize("target", ["scope", "events"])
def test_initial_symlink_is_denied_without_following(scope, target):
    file = scope if target == "scope" else scope / "cgroup.events"
    saved = file.with_name(file.name + ".saved")
    file.rename(saved)
    file.symlink_to(saved)
    with pytest.raises(FleetUnavailable):
        open_guard()


def test_child_cross_mount_cannot_be_accepted(scope, monkeypatch):
    root_inode = os.stat(scope.parent.parent).st_ino
    monkeypatch.setattr(groups, "_mount_id", lambda fd:
        7 if os.fstat(fd).st_ino == root_inode else 8)
    with pytest.raises(FleetUnavailable, match="identity"):
        open_guard()


def test_nonlinux_fails_before_open(scope, monkeypatch):
    monkeypatch.setattr(groups.sys, "platform", "darwin")
    monkeypatch.setattr(groups, "_open_anchor", lambda: pytest.fail("opened on macOS"))
    with pytest.raises(FleetUnavailable):
        open_guard()


@pytest.mark.parametrize("terminal", ["empty", "missing", "replaced"])
def test_coordinator_retains_exclusive_lease_until_descendants_are_empty(scope, tmp_path, terminal):
    with open_guard() as guard:
        root = tmp_path / "gate"
        FleetGate.initialize(root, owner_uid=os.getuid())
        identity = SimpleNamespace(pid=123, alive=True, closed=False)
        identity.is_alive = lambda: identity.alive
        identity.close = lambda: setattr(identity, "closed", True)

        def launch(argv):
            assert argv == ["trusted-fixture"]
            (scope / "cgroup.events").write_bytes(b"populated 1\nfrozen 0\n")
            return identity

        # The synthetic leader is deliberate. Real kernel flock ownership and
        # descriptor/path checks are exercised; no native scope is created.
        readiness = SimpleNamespace(startup=guard.require_empty,
            before_ci=lambda role, worker: guard.require_empty(),
            after_ci=lambda role, worker: guard.require_empty(),
            before_work=guard.require_empty, launch_work=launch,
            after_work=lambda worker: guard.require_empty(),
            finish_work=lambda worker: None,  # Explicit fake; no native work unit.
            before_resume=guard.require_empty,
            drain_admission=lambda owner: None,  # Explicit label API seam.
            resume_admission=lambda owner: owner.gate.resume(
                lambda: owner._idle_ready(guard.require_empty)))
        with FleetGate(root, owner_uid=os.getuid()) as gate:
            # Resources are injected here; the separate integration suite uses
            # the concrete retained resource guard with actual gate locks.
            coordinator = FleetCoordinator(gate, [], cast(Readiness, readiness), owner_uid=os.getuid(),
                resource_guard=cast(ResourceReadiness, SimpleNamespace(require_roles=lambda roles: None)),
                host_activity_guard=InjectedHostActivityGuard(), default_daemon_guard=InjectedDefaultDaemonGuard())
            operator = Peer(os.getpid(), os.getuid(), os.getgid(), -1)
            try:
                coordinator.dispatch(operator, {"action": "work", "argv": ["trusted-fixture"]})
                identity.alive = False
                coordinator.poll()
                assert gate.status()["leased"]
                assert not identity.closed
                with pytest.raises(FleetBusy):
                    coordinator.dispatch(operator, {"action": "resume"})
                if terminal != "empty":
                    file = scope / "cgroup.events"
                    file.unlink()
                    if terminal == "replaced":
                        file.write_bytes(b"populated 0\nfrozen 0\n")
                    with pytest.raises(FleetUnavailable):
                        coordinator.poll()
                    assert coordinator.fatal is not None
                    assert gate.status()["leased"] and gate.status()["drained"]
                    assert not identity.closed
                    return
                (scope / "cgroup.events").write_bytes(b"populated 0\nfrozen 0\n")
                coordinator.poll()
                assert not gate.status()["leased"]
                assert identity.closed
                assert gate.status()["drained"]
            finally:
                coordinator.close()


def test_reopened_guard_after_broker_loss_still_observes_residue(scope):
    with open_guard():
        (scope / "cgroup.events").write_bytes(b"populated 1\nfrozen 0\n")
    with open_guard() as recovered, pytest.raises(FleetBusy):
        recovered.require_empty()


@pytest.mark.parametrize("raw", [b"", b"mnt_id:\t0\n", b"mnt_id:\t-1\n",
    b"mnt_id:\t7\nmnt_id:\t7\n", b"mnt_id:\ttrue\n", b"mnt_id:\t07\n"])
def test_descriptor_mount_id_refuses_malformed_input(monkeypatch, raw):
    monkeypatch.setattr(groups, "_read_path", lambda path: raw)
    with pytest.raises(FleetUnavailable):
        _real_mount_id(123)


@pytest.mark.parametrize("mutation", ["valid", "wrong-device", "subtree", "wrong-path",
    "legacy", "duplicate", "missing", "bad-separator", "short", "trailing"])
def test_exact_cgroup2_mount_binding(scope, monkeypatch, mutation):
    with open_guard() as guard:
        fd = guard._descriptors[0]
        device = os.fstat(fd).st_dev
        row = ["7", "1", f"{os.major(device)}:{os.minor(device)}", "/",
               str(scope.parent.parent), "rw", "-", "cgroup2", "cgroup", "rw"]
        if mutation == "wrong-device":
            row[2] = "999:999"
        elif mutation == "subtree":
            row[3] = "/delegated"
        elif mutation == "wrong-path":
            row[4] = "/elsewhere"
        elif mutation == "legacy":
            row[7] = "cgroup"
        elif mutation == "bad-separator":
            row[6] = "?"
        elif mutation == "short":
            row = row[:4]
        elif mutation == "trailing":
            row.append("extra")
        payload = (" ".join(row) + "\n").encode()
        if mutation == "duplicate":
            payload *= 2
        elif mutation == "missing":
            payload = b""
        monkeypatch.setattr(groups, "_read_path", lambda path, limit: payload)
        if mutation == "valid":
            _real_validate_mount(fd)
        else:
            with pytest.raises(FleetUnavailable):
                _real_validate_mount(fd)


@pytest.mark.parametrize("field,value", [(4, 1234), (5, 1234), (3, 2),
    (0, 0o100666), (0, 0o104644), (0, 0o020644)])
def test_unprotected_regular_metadata_denied(tmp_path, monkeypatch, field, value):
    file = tmp_path / "kernel-file"
    file.write_bytes(b"")
    with file.open("rb") as stream:
        fields = list(os.fstat(stream.fileno()))
        fields[0] = 0o100644
        fields[4:6] = [0, 0]
        fields[field] = value
        monkeypatch.setattr(groups, "_stat", lambda fd: os.stat_result(fields))
        with pytest.raises(FleetUnavailable):
            groups._metadata(stream.fileno(), directory=False)


def test_bounded_read_does_not_truncate_success(tmp_path):
    file = tmp_path / "kernel-file"
    file.write_bytes(b"a" * 4097)
    with file.open("rb") as stream, pytest.raises(FleetUnavailable, match="bound"):
        groups._read(stream.fileno())


def test_observation_error_does_not_close_owned_guard(scope, monkeypatch):
    with open_guard() as guard:
        def unavailable(*args, **kwargs):
            raise PermissionError("injected unreadable kernel state")
        monkeypatch.setattr(groups, "_read", unavailable)
        with pytest.raises(FleetUnavailable):
            guard.require_empty()
        assert all(os.fstat(fd) for fd in guard._descriptors)


def test_shutdown_attempts_every_close_without_retrying_an_ambiguous_fd(scope, monkeypatch):
    guard = open_guard()
    descriptors = tuple(guard._descriptors)
    real_close = os.close
    calls = []

    def close(fd):
        calls.append(fd)
        real_close(fd)
        if fd == descriptors[-1]:
            raise OSError("injected close acknowledgement failure")

    with monkeypatch.context() as patch:
        patch.setattr(groups.os, "close", close)
        with pytest.raises(FleetUnavailable, match="cleanup"):
            guard.close()
        guard.close()
    assert calls == list(reversed(descriptors))
    for fd in descriptors:
        with pytest.raises(OSError):
            os.fstat(fd)


def test_mount_identity_is_read_from_the_calling_thread(monkeypatch):
    paths = []

    def read(path):
        paths.append(path)
        return b"mnt_id:\t7\n"

    monkeypatch.setattr(groups, "_read_path", read)
    assert _real_mount_id(9) == 7
    assert paths == ["/proc/thread-self/fdinfo/9"]


def test_context_is_read_from_the_calling_thread(monkeypatch):
    paths = []

    def stat_path(path):
        paths.append(path)
        return SimpleNamespace(st_dev=4, st_ino=100 + len(paths))

    with monkeypatch.context() as patch:
        patch.setattr(groups, "_read_path", lambda path, limit:
            b"00000000-a278-42f7-8da0-34d92e3aebcc\n")
        patch.setattr(groups.os, "stat", stat_path)
        context = groups._context()
    assert context[1:] == ((4, 101), (4, 102))
    assert paths == ["/proc/thread-self/ns/mnt", "/proc/thread-self/ns/cgroup"]
