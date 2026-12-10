"""Default caller and lifecycle checks; privileged positives use explicit seams."""

from dataclasses import replace
import fcntl
import os
import sys
from types import SimpleNamespace
from typing import cast

import pytest

import swan_fleet_default_daemon as module
import swan_fleet_docker as docker
import swan_fleet_activated_docker as activated
import swan_fleet_service as service
from swan_fleet_gate import FleetBusy, FleetGate, FleetUnavailable
from swan_fleet_coordinator import FleetCoordinator
from test_swan_fleet_coordinator import (
    Readiness, InjectedResourceGuard, InjectedHostActivityGuard, fleet,  # noqa: F401
)
from test_swan_fleet_service import observed  # noqa: F401
from test_swan_fleet_launch import launcher  # noqa: F401
from test_swan_fleet_runtime import candidate  # noqa: F401
from test_swan_fleet_archive_binding import bound  # noqa: F401
from test_swan_fleet_policy import tree  # noqa: F401
from test_swan_fleet_role_daemon import role_fleet  # noqa: F401


pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux default daemon integration")


def test_coordinator_cannot_omit_default_daemon_guard(tmp_path):
    root = tmp_path / "gate"
    FleetGate.initialize(root, owner_uid=os.getuid())
    coordinator = None
    with FleetGate(root, owner_uid=os.getuid()) as gate:
        try:
            with pytest.raises(FleetUnavailable, match="default daemon guard"):
                coordinator = FleetCoordinator(gate, [], Readiness(), owner_uid=os.getuid(),
                    resource_guard=InjectedResourceGuard(), host_activity_guard=InjectedHostActivityGuard())
        finally:
            if coordinator is not None:
                coordinator.close()


def test_default_daemon_guard_has_a_concrete_module():
    import swan_fleet_default_daemon
    assert callable(swan_fleet_default_daemon.DefaultDaemonGuard)


def default_profile(f, mode="direct"):
    policy = replace(f.daemon.docker, socket="/run/docker.sock", socket_gid=0,
        unit="docker.service", cgroup="/default.slice/docker.service", engine_id="reviewed-default",
        data_root="/var/lib/default-docker")
    if mode == "direct":
        return module.DirectDefaultPolicy(policy, f.state.context, f.daemon.cgroup_namespace)
    return activated.ActivatedPolicy(policy, "docker.socket", f.state.context,
        f.daemon.cgroup_namespace, "/usr/lib/systemd/systemd", "f" * 64, "/init.scope")


def default_observers(f, monkeypatch, mode="direct"):
    """Real held proc FD; explicit positive host-context and daemon API seams."""
    profile = default_profile(f, mode)
    result = docker.DockerObservation(profile.docker.engine_id, profile.docker.engine_version,
                                     300, 3000, "a" * 32, ())
    state = SimpleNamespace(result=result, calls=[], contexts=[], fail=None, mutate=None)
    def context(policy, proc, mount):
        os.fstat(proc)
        assert policy == profile
        state.contexts.append((proc, mount))
    def direct(policy):
        assert mode == "direct" and policy == profile.docker
        state.calls.append("direct")
        if state.mutate is not None: state.mutate()
        if state.fail is not None: raise state.fail
        return state.result
    def inherited(policy):
        assert mode == "activated" and policy == profile
        state.calls.append("activated")
        if state.mutate is not None: state.mutate()
        if state.fail is not None: raise state.fail
        return activated.ActivatedObservation(state.result, 100, "b" * 32,
            cast(module.activated.census.Endpoint, None))
    monkeypatch.setattr(module, "_host_context", context)
    monkeypatch.setattr(docker, "observe_daemon", direct)
    monkeypatch.setattr(activated, "observe_activated_daemon", inherited)
    return SimpleNamespace(f=f, profile=profile, guard=module.DefaultDaemonGuard(profile), state=state)


@pytest.fixture(params=["direct", "activated"])
def default_fixture(observed, monkeypatch, request):
    return default_observers(observed, monkeypatch, request.param)


def test_explicit_profile_uses_only_its_concrete_observer_and_closes_proc(default_fixture):
    d = default_fixture
    d.guard.require_idle(d.f.registry, (d.f.role,))
    mode = "direct" if type(d.profile) is module.DirectDefaultPolicy else "activated"
    assert d.state.calls == [mode] and len(d.state.contexts) == 2
    assert d.state.contexts[0] == d.state.contexts[1]
    with pytest.raises(OSError): os.fstat(d.state.contexts[0][0])


@pytest.mark.parametrize("kind", ["missing", "bare-docker", "dict", "context", "boot"])
def test_default_profile_never_auto_selects_an_endpoint(observed, kind):
    p = default_profile(observed)
    value = p
    if kind == "missing": value = None
    elif kind == "bare-docker": value = p.docker
    elif kind == "dict": value = {"docker":p.docker}
    elif kind == "context": value = replace(p, cgroup_namespace=(0, 1))
    else: value = replace(p, docker=replace(p.docker, boot_id="00000000-a278-42f7-8da0-34d92e3aebcc"))
    with pytest.raises(FleetUnavailable): module.DefaultDaemonGuard(cast(module.DefaultPolicy, value))


@pytest.mark.parametrize("kind", ["none", "wrong-type", "closed", "no-daemons", "extra-role",
    "empty", "duplicate", "wrong-parent", "partial-map"])
def test_default_guard_requires_exact_actual_private_registry(default_fixture, kind):
    d = default_fixture
    registry, roles = d.f.registry, (d.f.role,)
    if kind == "none": registry = None
    elif kind == "wrong-type": registry = SimpleNamespace(_daemons=d.f.registry._daemons)
    elif kind == "closed": registry._closed = True
    elif kind == "no-daemons": registry._daemons = None
    elif kind == "extra-role": roles = (replace(d.f.role, name="unknown"),)
    elif kind == "empty": roles = ()
    elif kind == "duplicate": roles = (d.f.role, d.f.role)
    elif kind == "wrong-parent": roles = (replace(d.f.role, cgroup="/elsewhere/a.service"),)
    else: registry._daemons = {}
    try:
        with pytest.raises(FleetUnavailable): d.guard.require_idle(registry, roles)
        assert d.state.calls == []
    finally:
        d.f.registry._closed = False


@pytest.mark.parametrize("kind", ["unit", "runner-unit", "engine", "gid", "socket", "data",
    "nested-data", "cross-category", "scope", "parent-scope", "mount", "pid", "cgroup-ns"])
def test_default_identity_cannot_alias_private_roles_or_context(default_fixture, kind):
    d = default_fixture
    p, private = d.profile, d.f.daemon
    if kind in {"unit", "engine", "gid", "socket", "data"}:
        key = {"unit":"unit", "engine":"engine_id", "gid":"socket_gid",
               "socket":"socket", "data":"data_root"}[kind]
        p = replace(p, docker=replace(p.docker, **{key:getattr(private.docker, key)}))
    elif kind == "runner-unit": p = replace(p, docker=replace(p.docker, unit=d.f.role.unit))
    elif kind in {"scope", "parent-scope"}:
        p = replace(p, docker=replace(p.docker, cgroup=private.cgroup_parent + ("/other.service" if kind == "scope" else "")))
    elif kind == "nested-data": p = replace(p, docker=replace(p.docker, data_root=private.docker.data_root + "/nested"))
    elif kind == "cross-category": p = replace(p, docker=replace(p.docker, socket=private.exec_root + "/docker.sock"))
    elif kind == "cgroup-ns": p = replace(p, cgroup_namespace=(4, 98765))
    else:
        ctx = list(p.host_context)
        ctx[1 if kind == "mount" else 2] = (4, 98765)
        p = replace(p, host_context=tuple(ctx))
    with pytest.raises(FleetUnavailable):
        module.DefaultDaemonGuard(p).require_idle(d.f.registry, (d.f.role,))
    assert d.state.calls == []


@pytest.mark.parametrize("state", ["created", "running", "restarting", "paused", "exited", "dead", "removing"])
def test_every_default_container_state_blocks(default_fixture, state):
    d = default_fixture
    d.state.result = replace(d.state.result, containers=(docker.ContainerObservation("a" * 64, state, docker.APPROVED_IMAGE),))
    with pytest.raises(FleetBusy, match="all-state container residue"):
        d.guard.require_idle(d.f.registry, (d.f.role,))


@pytest.mark.parametrize("kind", ["none", "false", "dict", "container-list", "engine", "version", "pid", "start", "invocation"])
def test_bad_receipt_cannot_establish_default_idle(default_fixture, kind):
    d = default_fixture
    r = d.state.result
    if kind == "none": r = None
    elif kind == "false": r = False
    elif kind == "dict": r = {"containers":[]}
    elif kind == "container-list": r = replace(r, containers=[])
    elif kind in {"engine", "version"}:
        key = "engine_id" if kind == "engine" else "engine_version"
        r = replace(r, **{key:"unknown"})
    elif kind == "pid": r = replace(r, pid=True)
    elif kind == "start": r = replace(r, starttime=0)
    else: r = replace(r, invocation_id="0" * 32)
    d.state.result = r
    with pytest.raises(FleetUnavailable, match="unexpected"):
        d.guard.require_idle(d.f.registry, (d.f.role,))


@pytest.mark.parametrize("fault", ["profile", "launch-map", "private-map", "closed", "context", "timeout"])
def test_late_policy_registry_or_context_change_denies(default_fixture, monkeypatch, fault):
    d = default_fixture
    budget = module.account._Budget()
    monkeypatch.setattr(module.account, "_Budget", lambda: budget)
    def change():
        if fault == "profile": d.guard.profile = replace(d.profile)
        elif fault == "launch-map": d.f.registry._policies = dict(d.f.registry._policies)
        elif fault == "private-map": d.f.registry._daemons = dict(d.f.registry._daemons)
        elif fault == "closed": d.f.registry._closed = True
        elif fault == "timeout": budget.deadline -= 10
        else:
            def refused(*args): raise FleetUnavailable("host context changed")
            monkeypatch.setattr(module, "_host_context", refused)
    d.state.mutate = change
    try:
        with pytest.raises(FleetUnavailable): d.guard.require_idle(d.f.registry, (d.f.role,))
    finally: d.f.registry._closed = False


@pytest.mark.parametrize("fault", [FleetBusy("occupied"), FleetUnavailable("lost identity")])
def test_observer_failure_identity_has_no_endpoint_fallback(default_fixture, fault):
    d = default_fixture
    d.state.fail = fault
    with pytest.raises(type(fault)) as caught: d.guard.require_idle(d.f.registry, (d.f.role,))
    assert caught.value is fault and len(d.state.calls) == 1


def test_actual_registry_and_original_worker_are_retained_under_default_checks(role_fleet, monkeypatch):
    r = role_fleet
    d = default_observers(r.f, monkeypatch)
    r.coordinator.default_daemon_guard = d.guard
    r.coordinator.dispatch(r.operator, {"action":"resume"})
    d.state.calls.clear()
    def under_lease():
        for name in ("transition.lock", "work.lock"):
            with (r.gate.root / name).open("rb") as lock:
                with pytest.raises(BlockingIOError): fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not r.worker.admission_finished
    d.state.mutate = under_lease
    r.coordinator.dispatch(r.peer, {"action":"ci-pre-main"})
    assert d.state.calls == ["direct", "direct"] and r.worker.admission_finished


@pytest.mark.parametrize("method", ["startup", "before-ci", "after-ci", "work", "after-work", "resume"])
@pytest.mark.parametrize("fault", ["busy", "unknown", "late-busy"])
def test_default_failure_retains_real_lease_or_denies_launch(role_fleet, monkeypatch, method, fault):
    r = role_fleet
    d = default_observers(r.f, monkeypatch)
    r.coordinator.default_daemon_guard = d.guard
    if method in {"before-ci", "after-ci"}: r.coordinator.dispatch(r.operator, {"action":"resume"})
    if method == "after-ci":
        r.coordinator.dispatch(r.peer, {"action":"ci-pre-main"})
        r.worker.alive = False
    elif method == "after-work":
        r.coordinator.dispatch(r.operator, {"action":"work", "argv":["true"]})
        r.host.work.alive = False
    failure = FleetUnavailable("default unknown") if fault == "unknown" else FleetBusy("default foreign container")
    if fault == "late-busy":
        callback = {"startup":"startup", "before-ci":"before_ci", "after-ci":"after_ci",
                    "work":"before_work", "after-work":"after_work", "resume":"before_resume"}[method]
        def late(*args): d.state.fail = failure
        setattr(r.host, callback, late)
    else: d.state.fail = failure
    def action():
        if method == "startup": r.coordinator._idle_ready(r.host.startup)
        elif method in {"after-ci", "after-work"}: r.coordinator.poll()
        elif method == "before-ci": r.coordinator.dispatch(r.peer, {"action":"ci-pre-main"})
        elif method == "work": r.coordinator.dispatch(r.operator, {"action":"work", "argv":["true"]})
        else: r.coordinator.dispatch(r.operator, {"action":"resume"})
    if method in {"after-ci", "after-work"} and fault != "unknown": action()
    else:
        with pytest.raises(type(failure)): action()
    assert r.gate.status()["leased"] is (method in {"after-ci", "after-work"})
    if method == "after-ci": assert not r.worker.closed and r.f.role.name in r.coordinator.jobs
    elif method == "after-work": assert not r.host.work.closed and r.coordinator.work is not None
    elif method == "before-ci": assert not r.worker.admission_finished
    elif method == "work": assert r.coordinator.work is None
    if fault == "unknown" and method != "startup": assert r.coordinator.fatal and r.gate.status()["drained"]


def test_live_work_poll_does_not_demand_idle_default_docker(role_fleet, monkeypatch):
    r = role_fleet
    d = default_observers(r.f, monkeypatch)
    r.coordinator.default_daemon_guard = d.guard
    r.coordinator.dispatch(r.operator, {"action":"work", "argv":["true"]})
    d.state.fail = FleetBusy("tracked work legitimately uses Docker")
    r.coordinator.poll()
    assert r.coordinator.work.identity is r.host.work and r.gate.status()["leased"]


@pytest.mark.parametrize("fault", [None, "uid", "gid", "proc", "mount", "cgroup",
    "pid1-mnt", "pid1-pid", "pid1-cgroup", "user"])
def test_host_context_binds_root_procfs_and_pid1_namespaces(observed, monkeypatch, fault):
    p = default_profile(observed)
    namespaces = {"mnt":p.host_context[1], "pid":p.host_context[2],
                  "cgroup":p.cgroup_namespace, "user":(4, 123)}
    monkeypatch.setattr(os, "getresuid", lambda: (1000, 0, 0) if fault == "uid" else (0, 0, 0))
    monkeypatch.setattr(os, "getresgid", lambda: (0, 1000, 0) if fault == "gid" else (0, 0, 0))
    monkeypatch.setattr(module.account, "_validate_proc", lambda fd: None if fault == "proc" else p.host_context)
    monkeypatch.setattr(module.cgroups, "_mount_id", lambda fd: 19 if fault == "mount" else 18)
    monkeypatch.setattr(module.cgroups, "_context", lambda: None if fault == "cgroup"
        else (*p.host_context[:2], p.cgroup_namespace))
    def namespace(pid, name):
        assert pid == 1
        return (4, 99999) if fault == "pid1-" + name else namespaces[name]
    monkeypatch.setattr(service, "_namespace", namespace)
    monkeypatch.setattr(service.launch, "_namespace", lambda name: (4, 88888) if fault == "user" else namespaces[name])
    fd = os.open("/proc", os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        if fault is None: module._host_context(p, fd, 18)
        else:
            with pytest.raises(FleetUnavailable): module._host_context(p, fd, 18)
    finally: os.close(fd)


def test_activated_wrapper_cannot_return_untyped_success(observed, monkeypatch):
    d = default_observers(observed, monkeypatch, "activated")
    monkeypatch.setattr(activated, "observe_activated_daemon", lambda profile: None)
    with pytest.raises(FleetUnavailable, match="unexpected activated"):
        d.guard.require_idle(d.f.registry, (d.f.role,))


@pytest.mark.parametrize("fault", [None, "busy", "unknown"])
def test_constructor_actually_checks_default_before_accepting_startup(default_fixture, monkeypatch, tmp_path, fault):
    d = default_fixture
    monkeypatch.setattr(os, "geteuid", os.getuid)
    monkeypatch.setattr(service, "os", SimpleNamespace(geteuid=lambda: 0))
    if fault is not None:
        d.state.fail = FleetBusy("default residue") if fault == "busy" else FleetUnavailable("default unknown")
    root = tmp_path / "default-startup"
    FleetGate.initialize(root, owner_uid=os.getuid())
    with FleetGate(root, owner_uid=os.getuid()) as gate:
        coordinator = None
        def start():
            return FleetCoordinator(gate, [d.f.role], Readiness(), owner_uid=os.getuid(),
                listener_registry=d.f.registry, resource_guard=InjectedResourceGuard(),
                host_activity_guard=InjectedHostActivityGuard(), default_daemon_guard=d.guard)
        try:
            if fault == "unknown":
                with pytest.raises(FleetUnavailable): start()
            else: coordinator = start()
            assert d.state.calls and gate.status() == {"drained":True, "leased":False}
        finally:
            if coordinator is not None: coordinator.close()


@pytest.mark.parametrize("value", [False, True, 0, {}])
def test_non_none_default_predicate_cannot_admit(fleet, value):
    coordinator, gate, host, identities, peer, operator = fleet
    coordinator.dispatch(operator, {"action":"resume"})
    coordinator.default_daemon_guard = SimpleNamespace(require_idle=lambda registry, roles: value)
    with pytest.raises(FleetUnavailable, match="unexpected value"):
        coordinator.dispatch(peer, {"action":"ci-pre-main"})
    assert coordinator.fatal and gate.status() == {"drained":True, "leased":False}
    assert not identities["a"].admission_finished
