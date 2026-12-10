"""Actual unprivileged thread/socket fixtures, never a privileged daemon trial."""

from contextlib import ExitStack, contextmanager
from dataclasses import replace
import errno
import fcntl
import json
import os
import select
import socket
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import cast

import pytest

import swan_fleet_daemon_census as census
from swan_fleet_cgroups import _mount_id
from swan_fleet_coordinator import socket_peer
from swan_fleet_gate import FleetBusy, FleetUnavailable
from swan_fleet_identity import LinuxIdentityProbe, ProcessIdentity
from test_swan_fleet_private_daemon import private_check_seams


pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux pidfd census")

CHILD = r'''
import ctypes, json, os, socket, sys, threading
ready, stop = threading.Event(), threading.Event()
state = {}
def worker():
    api = ctypes.CDLL(None, use_errno=True)
    if api.unshare(0x400) != 0:
        state["error"] = ctypes.get_errno()
        ready.set()
        return
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as private:
        private.bind(sys.argv[2])
        private.listen()
        state["tid"], state["fd"] = threading.get_native_id(), private.fileno()
        ready.set()
        stop.wait(10)
with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as primary:
    primary.bind(sys.argv[1])
    primary.listen()
    thread = threading.Thread(target=worker)
    thread.start()
    if not ready.wait(3):
        raise RuntimeError("thread did not start")
    print(json.dumps(state), flush=True)
    idle_stop, idle_ready = threading.Event(), threading.Event()
    idle_thread = None
    def idle(hidden=False):
        if hidden:
            api = ctypes.CDLL(None, use_errno=True)
            assert api.unshare(0x400) == 0
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as extra:
                extra.bind(sys.argv[2] + ".extra")
                extra.listen()
                idle_ready.set()
                idle_stop.wait(10)
        else:
            idle_ready.set()
            idle_stop.wait(10)
    while True:
        command = sys.stdin.buffer.read(1)
        if command in {b"b", b"h"}:
            idle_thread = threading.Thread(target=idle, args=(command == b"h",))
            idle_thread.start()
            assert idle_ready.wait(3)
            print("idle-started", flush=True)
        elif command == b"e":
            idle_stop.set()
            idle_thread.join(3)
            assert not idle_thread.is_alive()
            print("idle-stopped", flush=True)
        elif command == b"t":
            stop.set()
            thread.join(3)
            print("thread-stopped", flush=True)
        else:
            break
    idle_stop.set()
    if idle_thread is not None:
        idle_thread.join(3)
    stop.set()
    thread.join(3)
    assert not thread.is_alive()
'''


@contextmanager
def native_target(tmp_path):
    paths = (str(tmp_path / "primary.sock"), str(tmp_path / "thread.sock"))
    with subprocess.Popen([sys.executable, "-c", CHILD, *paths], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE) as child:
        try:
            assert child.stdout is not None
            assert select.select([child.stdout], [], [], 4)[0], "native fixture did not respond"
            state = json.loads(child.stdout.readline())
            if state.get("error") in {errno.EPERM, errno.ENOSYS, errno.EINVAL}:
                pytest.skip("native CLONE_FILES fixture unavailable: " + str(state["error"]))
            assert "error" not in state
            with ExitStack() as stack:
                connection = stack.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM))
                connection.connect(paths[0])
                peer = stack.enter_context(socket_peer(connection))
                probe = LinuxIdentityProbe()
                original = probe.process(peer.pid)
                proc = os.open("/proc", census._FLAGS | os.O_DIRECTORY)
                stack.callback(os.close, proc)
                directory = os.open(str(peer.pid), census._FLAGS | os.O_DIRECTORY, dir_fd=proc)
                stack.callback(os.close, directory)

                def check():
                    if not probe.pidfd_alive(peer.pidfd) or probe.process(peer.pid) != original:
                        raise FleetUnavailable("native fixture leader changed")

                view = SimpleNamespace(pid=peer.pid, fd=directory, proc=proc, mount=_mount_id(proc),
                                       check=check)
                def stop_thread():
                    assert child.stdin is not None and child.stdout is not None
                    child.stdin.write(b"t")
                    child.stdin.flush()
                    assert select.select([child.stdout], [], [], 3)[0]
                    assert child.stdout.readline() == b"thread-stopped\n"

                def idle_change(command):
                    assert child.stdin is not None and child.stdout is not None
                    child.stdin.write(command)
                    child.stdin.flush()
                    assert select.select([child.stdout], [], [], 3)[0]
                    expected = b"idle-started\n" if command in {b"b", b"h"} else b"idle-stopped\n"
                    assert child.stdout.readline() == expected

                state["idle_change"] = idle_change
                state["stop_thread"] = stop_thread
                yield cast(census.View, view), original, peer, paths, stack, state
        finally:
            assert child.stdin is not None
            child.stdin.write(b"x")
            child.stdin.flush()
            child.wait(timeout=4)
            assert child.stderr is not None
            assert child.returncode == 0, child.stderr.read().decode()



@pytest.mark.parametrize("change", ["birth", "exit"])
def test_native_between_check_thread_changes_are_freshly_authenticated(tmp_path, change):
    with native_target(tmp_path) as (view, original, peer, paths, stack, state):
        if change == "exit":
            state["idle_change"](b"b")
        guard = census.ListenerGuard(view, original, peer.pidfd, paths, stack, census.Budget())
        first = guard.check()
        state["idle_change"](b"b" if change == "birth" else b"e")
        assert guard.check() == first


@pytest.mark.parametrize("change", ["birth", "exit"])
def test_native_thread_changes_during_check_still_deny(tmp_path, monkeypatch, change):
    with native_target(tmp_path) as (view, original, peer, paths, stack, state):
        if change == "exit":
            state["idle_change"](b"b")
        guard = census.ListenerGuard(view, original, peer.pidfd, paths, stack, census.Budget())
        guard.check()
        original_map = guard._map
        changed = False

        def changing_map(thread):
            nonlocal changed
            result = original_map(thread)
            if not changed:
                changed = True
                state["idle_change"](b"b" if change == "birth" else b"e")
            return result

        monkeypatch.setattr(guard, "_map", changing_map)
        with pytest.raises((FleetUnavailable, OSError)):
            guard.check()
        assert changed



@pytest.mark.parametrize("failure", [False, True], ids=["success", "failure"])
def test_thread_snapshot_handles_close_when_check_finishes(tmp_path, monkeypatch, failure):
    retained = []
    initialize = census._Thread.__init__

    def record(self, *args, **kwargs):
        initialize(self, *args, **kwargs)
        retained.extend((self.fd, self.pidfd, self.directory))

    monkeypatch.setattr(census._Thread, "__init__", record)
    with native_target(tmp_path) as (view, original, peer, paths, stack, _state):
        guard = census.ListenerGuard(view, original, peer.pidfd, paths, stack, census.Budget())
        if failure:
            def denied(*args):
                raise PermissionError(errno.EPERM, "fixture permission failure")
            monkeypatch.setattr(census, "_getfd", denied)
            with pytest.raises(PermissionError):
                guard.check()
        else:
            guard.check()
        assert retained
        for fd in retained:
            with pytest.raises(OSError):
                os.fstat(fd)



def test_new_thread_hidden_listener_is_not_adopted(tmp_path):
    with native_target(tmp_path) as (view, original, peer, paths, stack, state):
        guard = census.ListenerGuard(view, original, peer.pidfd, paths, stack, census.Budget())
        guard.check()
        state["idle_change"](b"h")
        with pytest.raises(FleetUnavailable):
            guard.check()


def test_failed_new_thread_authentication_closes_partial_snapshot(tmp_path, monkeypatch):
    with native_target(tmp_path) as (view, original, peer, paths, stack, state):
        guard = census.ListenerGuard(view, original, peer.pidfd, paths, stack, census.Budget())
        guard.check()
        state["idle_change"](b"b")
        before = set(os.listdir("/proc/self/fd"))
        read = census._task
        observed = []

        def changed(*args, **kwargs):
            value = read(*args, **kwargs)
            observed.append(value)
            raise FleetUnavailable("fixture current thread identity unavailable")

        monkeypatch.setattr(census, "_task", changed)
        with pytest.raises(FleetUnavailable, match="current thread identity unavailable"):
            guard.check()
        assert observed
        assert set(os.listdir("/proc/self/fd")) == before


@pytest.mark.parametrize("change", ["birth", "lifetime"])
def test_late_thread_change_during_retained_listener_check_denies(tmp_path, monkeypatch, change):
    with native_target(tmp_path) as (view, original, peer, paths, stack, state):
        guard = census.ListenerGuard(view, original, peer.pidfd, paths, stack, census.Budget())
        guard.check()
        read_endpoint, read_task = census._endpoint, census._task
        changed = False

        def changing_endpoint(fd):
            nonlocal changed
            result = read_endpoint(fd)
            # Held descriptors are inspected only after the full FD/thread census.
            if fd in guard.held.values() and not changed:
                changed = True
                if change == "birth":
                    state["idle_change"](b"b")
            return result

        def changing_task(*args, **kwargs):
            result = read_task(*args, **kwargs)
            if changed and change == "lifetime":
                return replace(result, starttime=result.starttime + 1)
            return result

        monkeypatch.setattr(census, "_endpoint", changing_endpoint)
        monkeypatch.setattr(census, "_task", changing_task)
        message = ("population changed during final recheck" if change == "birth"
                   else "original daemon thread lifetime changed")
        with pytest.raises(FleetUnavailable, match=message):
            guard.check()
        assert changed


def test_native_unshared_thread_listener_is_observed(tmp_path):
    with native_target(tmp_path) as (view, original, peer, paths, stack, state):
        guard = census.ListenerGuard(view, original, peer.pidfd, paths, stack, census.Budget())
        first = guard.check()
        assert guard.check() == first
        assert {item.address for item in first} == {os.fsencode(path) for path in paths}
        assert state["tid"] != original.pid
        with pytest.raises(OSError) as caught:
            census._getfd(peer.pidfd, state["fd"])
        assert caught.value.errno == errno.EBADF  # Leader really does not own it.
        assert len({item.cookie for item in first}) == 2
        fds = list(guard.held.values())
    for fd in fds:
        with pytest.raises(OSError):
            os.fstat(fd)


def test_native_leader_only_allowlist_cannot_hide_thread_listener(tmp_path):
    with native_target(tmp_path) as (view, original, peer, paths, stack, _state):
        guard = census.ListenerGuard(view, original, peer.pidfd, paths[:1], stack, census.Budget())
        with pytest.raises(FleetUnavailable):
            guard.check()


def test_native_socket_metadata_does_not_change_shared_flags(tmp_path):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM | socket.SOCK_NONBLOCK) as listener:
        listener.bind(str(tmp_path / "passive.sock"))
        listener.listen()
        before = fcntl.fcntl(listener.fileno(), fcntl.F_GETFL)
        default = socket.getdefaulttimeout()
        try:
            socket.setdefaulttimeout(0.2)
            actual = census._endpoint(listener.fileno())
        finally:
            socket.setdefaulttimeout(default)
        assert actual is not None and actual.accepting
        assert actual.address == os.fsencode(tmp_path / "passive.sock")
        assert fcntl.fcntl(listener.fileno(), fcntl.F_GETFL) == before


@pytest.mark.parametrize("family,kind", [(socket.AF_INET, socket.SOCK_STREAM),
    (socket.AF_INET, socket.SOCK_DGRAM), (socket.AF_UNIX, socket.SOCK_DGRAM)])
def test_native_nonprofile_endpoints_are_rejected(tmp_path, family, kind):
    with socket.socket(family, kind) as listener:
        listener.bind(str(tmp_path / "other.sock") if family == socket.AF_UNIX else ("127.0.0.1", 0))
        if kind == socket.SOCK_STREAM:
            listener.listen()
        item = census._endpoint(listener.fileno())
        assert item is not None
        with pytest.raises(FleetUnavailable):
            census._require_endpoints((item,), ("/expected.sock",))


def test_native_unbound_socket_is_not_a_listener():
    with socket.socket() as connection:
        assert census._endpoint(connection.fileno()) is None


def test_pidfd_getfd_native_identity_and_cloexec():
    with socket.socket() as original:
        pidfd = os.pidfd_open(os.getpid())
        try:
            duplicate = census._getfd(pidfd, original.fileno())
            try:
                assert os.fstat(duplicate).st_ino == os.fstat(original.fileno()).st_ino
                assert not os.get_inheritable(duplicate)
            finally:
                os.close(duplicate)
        finally:
            os.close(pidfd)


@pytest.mark.parametrize("changed", ["address", "cookie", "kind", "family", "accepting"])
def test_listener_identity_is_not_just_a_path(tmp_path, changed):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        path = str(tmp_path / "identity.sock")
        listener.bind(path)
        listener.listen()
        original = census._endpoint(listener.fileno())
        assert original is not None
        values = {"address": b"/foreign", "cookie": original.cookie + 1,
                  "kind": socket.SOCK_DGRAM, "family": socket.AF_INET, "accepting": False}
        modified = replace(original, **{changed: values[changed]})
        assert modified != original
        if changed != "cookie":
            with pytest.raises(FleetUnavailable):
                census._require_endpoints((modified,), (path,))


def test_duplicate_named_listeners_are_not_deduplicated_by_path(tmp_path):
    path = str(tmp_path / "same.sock")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as first:
        first.bind(path)
        first.listen()
        os.unlink(path)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as second:
            second.bind(path)
            second.listen()
            items = (census._endpoint(first.fileno()), census._endpoint(second.fileno()))
            assert items[0] is not None and items[1] is not None
            with pytest.raises(FleetUnavailable):
                census._require_endpoints(cast(tuple[census.Endpoint, ...], items), (path,))


def test_only_original_managed_child_is_allowed():
    expected = census.Child(102, 101, 77)
    assert census.require_children((expected,), expected) is None
    with pytest.raises(FleetUnavailable):
        census.require_children((), expected)
    with pytest.raises(FleetUnavailable):
        census.require_children((replace(expected, starttime=78),), expected)
    with pytest.raises(FleetBusy):
        census.require_children((expected, census.Child(103, 102, 79)), expected)


@pytest.mark.parametrize("number", ["00", "01", "-1", "4294967295", " 1"])
def test_malformed_proc_indices_fail(tmp_path, number):
    (tmp_path / number).touch()
    fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with pytest.raises(FleetUnavailable):
            census._entries(fd, 100, zero=True)
    finally:
        os.close(fd)


def test_proc_entries_count_bound(tmp_path):
    for name in ("0", "1", "2"):
        (tmp_path / name).touch()
    fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        assert census._entries(fd, 3, zero=True) == (0, 1, 2)
        with pytest.raises(FleetUnavailable):
            census._entries(fd, 2, zero=True)
    finally:
        os.close(fd)


def test_private_checks_must_invoke_runtime_census(private_check_seams):
    guard, _probe, _views, _checks = private_check_seams
    calls = []
    guard.runtime = SimpleNamespace(check=lambda: calls.append("actual-census"))
    guard.check()
    assert calls == ["actual-census"]


def test_private_checks_do_not_swallow_census_failure(private_check_seams):
    guard, _probe, _views, _checks = private_check_seams

    def unavailable():
        raise FleetUnavailable("owned-listener visibility lost")

    guard.runtime = SimpleNamespace(check=unavailable)
    with pytest.raises(FleetUnavailable):
        guard.check()


def test_original_thread_exit_cannot_reacquire_an_empty_table(tmp_path):
    with native_target(tmp_path) as (view, original, peer, paths, stack, state):
        guard = census.ListenerGuard(view, original, peer.pidfd, paths, stack, census.Budget())
        guard.check()
        state["stop_thread"]()
        assert LinuxIdentityProbe().pidfd_alive(peer.pidfd)
        with pytest.raises((FleetUnavailable, OSError)):
            guard.check()


@pytest.mark.parametrize("failure", ["permission", "descriptor-reuse", "visit-bound", "late-object"])
def test_native_census_failure_is_not_empty(tmp_path, monkeypatch, failure):
    with native_target(tmp_path) as (view, original, peer, paths, stack, _state):
        guard = census.ListenerGuard(view, original, peer.pidfd, paths, stack, census.Budget())
        guard.check()
        duplicates = []
        real_endpoint = census._endpoint
        if failure == "permission":
            def denied(pidfd, number):
                raise PermissionError(errno.EPERM, "ptrace denied")
            monkeypatch.setattr(census, "_getfd", denied)
        elif failure == "descriptor-reuse":
            def wrong(pidfd, number):
                fd = os.open("/dev/null", os.O_RDONLY | os.O_CLOEXEC)
                duplicates.append(fd)
                return fd
            monkeypatch.setattr(census, "_getfd", wrong)
        elif failure == "visit-bound":
            monkeypatch.setattr(census, "_VISITS", guard.budget.descriptors)
        else:
            def changed(fd):
                result = real_endpoint(fd)
                return None if result is None else replace(result, cookie=result.cookie + 1)
            monkeypatch.setattr(census, "_endpoint", changed)
        with pytest.raises((FleetUnavailable, OSError)):
            guard.check()
        for fd in duplicates:
            with pytest.raises(OSError):
                os.fstat(fd)


def test_descriptor_budget_is_shared_across_guards(monkeypatch):
    budget = census.Budget()
    monkeypatch.setattr(census, "_VISITS", 2)
    budget.visit()
    budget.visit()
    with pytest.raises(FleetUnavailable):
        budget.visit()


def proc_stat(pid, parent, start):
    return f"{pid} (fixture) " + " ".join(["S", str(parent), *(["0"] * 17), str(start)]) + "\n"


@pytest.fixture
def proc_fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(census, "_mount_id", lambda fd: 17)
    import swan_fleet_account_census as accounts
    monkeypatch.setattr(accounts, "_mount_id", lambda fd: 17)
    for pid, parent, start in ((101, 1, 71), (102, 101, 72), (103, 1, 73)):
        directory = tmp_path / str(pid)
        directory.mkdir()
        (directory / "stat").write_text(proc_stat(pid, parent, start))
    fd = os.open(tmp_path, census._FLAGS | os.O_DIRECTORY)
    try:
        yield tmp_path, fd
    finally:
        os.close(fd)


def test_global_ppid_census_includes_children_created_by_any_thread(proc_fixture):
    path, fd = proc_fixture
    assert census.direct_children(fd, (101, 102), census.Budget()) == (census.Child(102, 101, 72),)
    (path / "103" / "stat").write_text(proc_stat(103, 102, 73))
    assert census.direct_children(fd, (101, 102), census.Budget()) == (
        census.Child(102, 101, 72), census.Child(103, 102, 73))


@pytest.mark.parametrize("failure", ["missing", "malformed", "overmounted", "process-bound", "late-parent"])
def test_child_census_visibility_failures_are_not_absence(proc_fixture, monkeypatch, failure):
    path, fd = proc_fixture
    budget = census.Budget()
    if failure == "missing":
        (path / "102" / "stat").unlink()
    elif failure == "malformed":
        (path / "102" / "stat").write_text("invalid")
    elif failure == "overmounted":
        monkeypatch.setattr(census, "_mount_id", lambda value: 17 if value == fd else 18)
    elif failure == "process-bound":
        budget.processes = 16384
    else:
        read = census._read_at
        reads = []
        def changed(directory, name, mount, budget):
            raw = read(directory, name, mount, budget)
            if raw.startswith("102 "):
                reads.append(1)
                if len(reads) > 1:
                    return proc_stat(102, 1, 72)
            return raw
        monkeypatch.setattr(census, "_read_at", changed)
    with pytest.raises((FleetUnavailable, OSError)):
        census.direct_children(fd, (101, 102), budget)


@pytest.fixture
def runtime_seams(monkeypatch):
    runtime = object.__new__(census.RuntimeCensus)
    runtime.budget = census.Budget()
    runtime.views = cast(tuple[census.View, census.View],
                         (SimpleNamespace(proc=71), SimpleNamespace(proc=71)))
    runtime.processes = cast(tuple[ProcessIdentity, ProcessIdentity],
        (SimpleNamespace(pid=101), SimpleNamespace(pid=102, starttime=72)))
    runtime.guards = cast(tuple[census.ListenerGuard, ...],
                         (SimpleNamespace(check=lambda: ()), SimpleNamespace(check=lambda: ())))
    runtime.original, runtime.observations = None, 0
    expected = census.Child(102, 101, 72)
    monkeypatch.setattr(census, "direct_children", lambda proc, parents, budget: (expected,))
    return runtime, expected


def test_runtime_result_requires_two_complete_observations(runtime_seams):
    runtime, expected = runtime_seams
    with pytest.raises(FleetUnavailable):
        runtime.result()
    runtime.check()
    with pytest.raises(FleetUnavailable):
        runtime.result()
    runtime.check()
    assert runtime.result().children == (expected,)


@pytest.mark.parametrize("failure", ["missing", "extra", "changed", "listener", "deadline"])
def test_runtime_cannot_return_partial_success(runtime_seams, monkeypatch, failure):
    runtime, expected = runtime_seams
    runtime.check()
    if failure == "missing":
        monkeypatch.setattr(census, "direct_children", lambda *args: ())
    elif failure == "extra":
        monkeypatch.setattr(census, "direct_children", lambda *args: (expected, census.Child(103, 102, 73)))
    elif failure == "changed":
        observations = iter(((expected,), ()))
        monkeypatch.setattr(census, "direct_children", lambda *args: next(observations))
    elif failure == "listener":
        def unknown():
            raise FleetUnavailable("listener changed")
        runtime.guards[1].check = unknown
    else:
        runtime.budget.deadline = time.monotonic() - 1
    with pytest.raises((FleetUnavailable, FleetBusy)):
        runtime.check()
    assert runtime.observations == 1


def test_failed_refresh_cannot_return_a_prior_success(runtime_seams, monkeypatch):
    runtime, _expected = runtime_seams
    runtime.check()
    runtime.check()
    assert runtime.result()
    monkeypatch.setattr(census, "direct_children", lambda *args: ())
    with pytest.raises(FleetUnavailable):
        runtime.check()
    with pytest.raises(FleetUnavailable):
        runtime.result()
