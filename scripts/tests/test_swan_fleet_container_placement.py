"""Actual Unix/proc/pidfd fixtures; privileged daemon/scope context is explicit."""

from contextlib import ExitStack
from dataclasses import replace
import importlib
import os
from pathlib import PurePosixPath
import select
import socket
import subprocess
import sys
from types import SimpleNamespace
from typing import Callable

import pytest

import swan_fleet_docker as docker
import swan_fleet_container_placement as placement
import swan_fleet_private_daemon as private
from swan_fleet_gate import FleetBusy, FleetUnavailable
from swan_fleet_identity import LinuxIdentityProbe
from test_swan_fleet_docker import native_seams, policy as docker_policy, response, sample, server
from test_swan_fleet_private_daemon import policy as private_policy


pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux container placement")
ID = "b" * 64
CTX = ("00000000-2e70-4341-8e4e-8b67b2adbaa3", (5, 21), (5, 22))
CGNS = (5, 23)


def policy(path="/run/cm-role/docker.sock"):
    return placement.PlacementPolicy(docker_policy(path), CTX, CGNS, "/cm.slice")


def item(state="running", ident=ID):
    return docker.ContainerObservation(ident, state, docker.APPROVED_IMAGE)


def detail(state="running", pid=123, ident=ID):
    return {"Id": ident, "Image": docker.APPROVED_IMAGE,
        "HostConfig": {"CgroupParent": ""}, "State": {"Status": state, "Pid": pid,
        "StartedAt": "2026-09-10T00:00:00Z", "Running": state in {"running", "paused"},
        "Paused": state == "paused", "Restarting": state == "restarting", "Dead": state == "dead"}}


def api_values(container):
    return sample([{"Id": container.id, "State": container.state, "ImageID": container.image_id}])


@pytest.fixture
def context_seams(monkeypatch):
    monkeypatch.setattr(placement.account, "_validate_proc", lambda fd: CTX)
    monkeypatch.setattr(placement.cgroups, "_context", lambda: (CTX[0], CTX[1], CGNS))


@pytest.fixture
def placement_seams(context_seams, monkeypatch):
    groups = []

    class Group:
        def __init__(self, pid, scope, proc, p, paused, stack, budget):
            self.pid, self.scope, self.checks, self.alive = pid, scope, 0, True
            self.scope_identity = placement.cgroups.ScopeIdentity(CTX[0], CTX[1], CGNS, 22, 5, 42)
            value = placement.account.TaskIdentity(pid, pid, 77, 77, 22, "",
                (65534, 65534, 65534, 65534), (65534, 65534, 65534, 65534), scope)
            self.threads = [SimpleNamespace(original=value)]
            groups.append(self)

        def check(self):
            self.checks += 1
            if not self.alive:
                raise FleetUnavailable("original fixture init exited")

    monkeypatch.setattr(placement, "_InitGroup", Group)
    return groups


def test_placement_observer_exists():
    placement = importlib.import_module("swan_fleet_container_placement")
    assert callable(placement.observe_container_placement)


def test_inspection_uses_held_daemon_session(tmp_path, native_seams):
    item = {"Id": ID, "State": "created", "ImageID": docker.APPROVED_IMAGE}
    raw = {"Id": ID, "State": {"Status": "created", "Pid": 0}}
    with server(tmp_path, [response(v) for v in sample([item])] + [response(raw)]) as (path, requests):
        with ExitStack() as stack:
            session = docker._DaemonSession(docker_policy(path), stack, docker.time.monotonic() + 5)
            session.sample()
            assert session.inspect_container(ID) == raw
            assert len(session.identity.peers) == 5
            for peer in session.identity.peers:
                os.fstat(peer.pidfd)
        assert requests[-1].startswith(f"GET /v1.52/containers/{ID}/json ".encode())


@pytest.mark.parametrize("ident", ["b", "B" * 64, "../info", ID + "?size=1", "c" * 64])
def test_inspection_requires_a_censused_exact_id(tmp_path, native_seams, ident):
    with server(tmp_path, [response(v) for v in sample()]) as (path, requests):
        with ExitStack() as stack:
            session = docker._DaemonSession(docker_policy(path), stack, docker.time.monotonic() + 5)
            session.sample()
            with pytest.raises(FleetUnavailable):
                session.inspect_container(ident)
        assert len(requests) == 4


def test_inspection_attempts_are_bounded(tmp_path, native_seams):
    values = api_values(item("created")) + [detail("created", 0)] * 2
    with server(tmp_path, [response(v) for v in values]) as (path, requests):
        with ExitStack() as stack:
            session = docker._DaemonSession(docker_policy(path), stack, docker.time.monotonic() + 5)
            with pytest.raises(FleetUnavailable):
                session.inspect_container(ID)
            session.sample()
            session.inspect_container(ID)
            session.inspect_container(ID)
            with pytest.raises(FleetUnavailable):
                session.inspect_container(ID)
        assert len(requests) == 6


@pytest.mark.parametrize("state,pid", [("running", 123), ("paused", 123),
    ("created", 0), ("exited", 0), ("dead", 0)])
def test_live_and_inactive_inspection_states(state, pid):
    raw = detail(state, pid)
    actual = placement._inspection(item(state), raw, "/cm.slice")
    assert actual.pid == pid
    assert actual.configured_parent == ""
    raw["HostConfig"]["CgroupParent"] = "cm.slice"
    assert placement._inspection(item(state), raw, "/cm.slice").configured_parent == "cm.slice"


@pytest.mark.parametrize("section,key,value", [
    (None, "Id", "c" * 64), (None, "Image", "sha256:" + "c" * 64),
    (None, "State", None), (None, "HostConfig", None),
    ("State", "Status", "exited"), ("State", "Pid", True), ("State", "Pid", 0),
    ("State", "Pid", -1), ("State", "Pid", "123"), ("State", "Pid", 2**31),
    ("State", "Running", 1), ("State", "Running", False),
    ("State", "Paused", True), ("State", "Restarting", True), ("State", "Dead", True),
    ("State", "StartedAt", ""), ("State", "StartedAt", "x" * 129),
    ("HostConfig", "CgroupParent", "/foreign.slice"), ("HostConfig", "CgroupParent", None),
])
def test_inspection_requires_typed_census_binding(section, key, value):
    raw = detail()
    target = raw if section is None else raw[section]
    target[key] = value
    with pytest.raises(FleetUnavailable):
        placement._inspection(item(), raw, "/cm.slice")


@pytest.mark.parametrize("state", ["created", "exited", "dead"])
def test_inactive_pid_never_means_no_process_without_zero(state):
    with pytest.raises(FleetUnavailable):
        placement._inspection(item(state), detail(state, 123), "/cm.slice")


@pytest.mark.parametrize("state", ["restarting", "removing"])
def test_transitions_remain_busy(state):
    with pytest.raises(FleetBusy):
        placement._inspection(item(state), detail(state, 0), "/cm.slice")


@pytest.mark.parametrize("field,value", [
    ("parent", "/"), ("parent", "/foreign.slice"), ("parent", "/cm.slice/.."),
    ("host_context", ("other", CTX[1], CTX[2])),
    ("host_context", (CTX[0], (True, 21), CTX[2])),
    ("host_context", [CTX[0], CTX[1], CTX[2]]),
    ("cgroup_namespace", (5, False)), ("cgroup_namespace", (5, 0)),
    ("cgroup_namespace", (5,)), ("cgroup_namespace", None),
])
def test_reviewed_policy_is_required_before_api(monkeypatch, field, value):
    def unexpected(*args):
        pytest.fail("invalid placement policy reached the API")

    monkeypatch.setattr(placement, "_DaemonSession", unexpected)
    with pytest.raises(FleetUnavailable):
        placement.observe_container_placement(replace(policy(), **{field: value}))


@pytest.mark.parametrize("state,pid", [("running", 123), ("paused", 123), ("created", 0), ("exited", 0)])
def test_actual_api_composition_retains_init_and_all_peer_fds(
        tmp_path, native_seams, placement_seams, state, pid):
    raw, container = detail(state, pid), item(state)
    values = api_values(container) + [raw] + api_values(container) + [raw]
    with server(tmp_path, [response(v) for v in values]) as (path, requests):
        observed = placement.observe_container_placement(policy(path))
        assert observed.authority == "container_init_placement_not_readiness"
        assert observed.docker.containers == (container,)
        found, = observed.containers
        assert found.inspection.pid == pid
        if pid:
            assert found.scope == "/cm.slice/docker-" + ID + ".scope"
            assert placement_seams[0].checks >= 3
            assert len(found.init_threads) == 1
        else:
            assert found.scope is None and found.scope_identity is None and found.init_threads == ()
        assert len(requests) == 10
    for peer in native_seams[1]:
        with pytest.raises(OSError):
            os.fstat(peer.pidfd)


@pytest.mark.parametrize("drift", ["pid", "start", "parent", "census", "exit", "context", "namespace"])
def test_late_api_kernel_or_context_drift_cannot_return_success(
        tmp_path, native_seams, placement_seams, monkeypatch, drift):
    raw, changed = detail(), detail()
    last = api_values(item())
    if drift == "pid":
        changed["State"]["Pid"] = 124
    elif drift == "start":
        changed["State"]["StartedAt"] = "2026-09-10T00:00:01Z"
    elif drift == "parent":
        changed["HostConfig"]["CgroupParent"] = "cm.slice"
    elif drift == "census":
        last = sample()

    def final(connection):
        if drift == "exit":
            placement_seams[0].alive = False
        elif drift == "context":
            monkeypatch.setattr(placement.account, "_validate_proc", lambda fd: ("new", CTX[1], CTX[2]))
        elif drift == "namespace":
            monkeypatch.setattr(placement.cgroups, "_context", lambda: (CTX[0], CTX[1], (5, 99)))
        connection.sendall(response(changed))

    values: list[bytes | Callable[[socket.socket], None]] = [
        response(v) for v in api_values(item()) + [raw] + last]
    if drift != "census":
        values.append(final)
    with server(tmp_path, values) as (path, _requests):
        with pytest.raises(FleetUnavailable):
            placement.observe_container_placement(policy(path))


@pytest.mark.parametrize("when", ["entry", "finish"])
def test_private_observer_requires_placement(tmp_path, native_seams, monkeypatch, when):
    calls = []

    class Guard:
        def __init__(self, p, session, stack):
            calls.append("entry")
            if when == "entry":
                raise FleetUnavailable("placement entry denied")

        def finish(self):
            calls.append("finish")
            raise FleetUnavailable("placement final denied")

    class Private:
        def __init__(self, p, session, stack):
            self.parent = session.identity.original[0]
            self.child = session.identity.original[0]
            self.original_mounts = ()
            self.views = [SimpleNamespace(namespace=(5, 99))]
            self.runtime = SimpleNamespace(result=lambda: private.Census((), (), ()))

        def check(self):
            pass

    monkeypatch.setattr(private, "PlacementGuard", Guard)
    monkeypatch.setattr(private, "_PrivateGuard", Private)
    monkeypatch.setattr(private, "SubtreeGuard", lambda *args, **kwargs:
        SimpleNamespace(finish=lambda: None))
    values = sample() if when == "entry" else sample() * 2
    with server(tmp_path, [response(v) for v in values]) as (path, _requests):
        p = replace(private_policy(), docker=docker_policy(path))
        with pytest.raises(FleetUnavailable, match="placement"):
            private.observe_private_daemon(p)
    assert calls == (["entry"] if when == "entry" else ["entry", "finish"])


@pytest.fixture
def native_init():
    code = ("import sys,threading; stop=threading.Event(); "
            "t=threading.Thread(target=stop.wait); t.start(); "
            "print('ready',flush=True); sys.stdin.readline(); stop.set(); t.join()")
    child = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert child.stdout is not None and child.stdin is not None
    try:
        assert select.select([child.stdout], [], [], 3)[0]
        assert child.stdout.readline() == "ready\n"
        with ExitStack() as stack:
            proc = os.open("/proc", placement._FLAGS)
            stack.callback(os.close, proc)
            context = placement.account._validate_proc(proc)
            namespace = placement.cgroups._context()[2]
            scope = LinuxIdentityProbe().process(child.pid).cgroup
            p = placement.PlacementPolicy(replace(docker_policy(), boot_id=context[0]),
                                           context, namespace, str(PurePosixPath(scope).parent))
            budget = placement.account._Budget()
            group = placement._InitGroup(child.pid, scope, proc, p, False, stack, budget)
            yield group, child
    finally:
        child.stdin.close()
        try:
            child.wait(timeout=3)
        except subprocess.TimeoutExpired:
            child.kill()  # Owned fixture only; never an observed fleet workload.
            child.wait(timeout=3)
        child.stdout.close()
        assert child.stderr is not None
        child.stderr.close()


def test_native_init_thread_and_scope_identity(native_init):
    group, child = native_init
    group.check()
    assert child.pid in group.tids and len(group.tids) == 2
    assert all(thread.original.cgroup == group.scope for thread in group.threads)
    assert len({thread.descriptor for thread in group.threads}) == 2


def test_native_original_init_exit_is_not_adopted(native_init):
    group, child = native_init
    child.stdin.write("\n")
    child.stdin.flush()
    child.wait(timeout=3)
    # The private kernel helper may surface ENOENT; the public observer maps it
    # to FleetUnavailable. Neither path can return a replacement lifetime.
    with pytest.raises((FleetUnavailable, OSError)):
        group.check()


def test_native_thread_wrong_scope_is_rejected(native_init):
    group, _child = native_init
    group.threads[-1].expected += "/foreign"
    with pytest.raises(FleetUnavailable):
        group.check()


def test_native_owned_descriptors_close_without_touching_borrowed_proc(native_init):
    group, child = native_init
    with ExitStack() as stack:
        copied = placement._InitGroup(child.pid, group.scope, group.proc, group.policy,
                                      False, stack, placement.account._Budget())
        held = [copied.pidfd, copied.fd, copied.task_root, *copied.guard._descriptors]
        held.extend(fd for thread in copied.threads for fd in (thread.fd, thread.pidfd))
    for fd in held:
        with pytest.raises(OSError):
            os.fstat(fd)
    os.fstat(group.proc)
    group.check()


@pytest.mark.parametrize("change", ["empty", "frozen", "scope", "namespace", "inode"])
def test_native_group_rejects_changed_scope_receipt(native_init, monkeypatch, change):
    group, _child = native_init
    before = group.guard.observe()
    if change == "empty":
        after = replace(before, last=replace(before.last, populated=False))
    elif change == "frozen":
        after = replace(before, last=replace(before.last, frozen=True))
    elif change == "scope":
        after = replace(before, cgroup=before.cgroup + "/foreign")
    elif change == "namespace":
        after = replace(before, identity=replace(before.identity, cgroup_namespace=(1, 2)))
    else:
        after = replace(before, identity=replace(before.identity, inode=before.identity.inode + 1))
    monkeypatch.setattr(group.guard, "observe", lambda: after)
    with pytest.raises(FleetUnavailable):
        group.check()


@pytest.mark.parametrize("field", ["uids", "gids", "starttime", "ppid"])
def test_native_thread_original_metadata_cannot_be_replaced(native_init, field):
    group, _child = native_init
    thread = group.threads[-1]
    original = getattr(thread.original, field)
    value = tuple(part + 1 for part in original) if isinstance(original, tuple) else original + 1
    thread.original = replace(thread.original, **{field: value})
    with pytest.raises(FleetUnavailable):
        group.check()


def test_placement_count_bound_precedes_inspection(tmp_path, native_seams, context_seams, monkeypatch):
    monkeypatch.setattr(placement, "_CONTAINERS", 0)
    with server(tmp_path, [response(v) for v in api_values(item())]) as (path, requests):
        with pytest.raises(FleetUnavailable, match="count"):
            placement.observe_container_placement(policy(path))
        assert len(requests) == 4


def test_consumed_placement_guard_cannot_return_cached_success(tmp_path, native_seams, context_seams):
    raw = detail("created", 0)
    values = api_values(item("created")) + [raw] + api_values(item("created")) + [raw]
    with server(tmp_path, [response(v) for v in values]) as (path, requests):
        with ExitStack() as stack:
            session = docker._DaemonSession(docker_policy(path), stack, docker.time.monotonic() + 5)
            session.sample()
            guard = placement.PlacementGuard(policy(path), session, stack)
            with pytest.raises(FleetUnavailable, match="incomplete"):
                guard.finish()
            session.sample()
            with pytest.raises(FleetUnavailable, match="consumed"):
                guard.finish()
        assert len(requests) == 9  # No second inspection after a failed finish.


def test_placement_deadline_is_not_reset_at_second_inspection(
        tmp_path, native_seams, placement_seams, monkeypatch):
    def late(connection):
        previous = placement.time.monotonic
        monkeypatch.setattr(placement.time, "monotonic", lambda: previous() + 6)
        connection.sendall(response(detail()))

    values = [response(v) for v in api_values(item()) + [detail()] + api_values(item())] + [late]
    with server(tmp_path, values) as (path, _requests):
        with pytest.raises(FleetUnavailable):
            placement.observe_container_placement(policy(path))
