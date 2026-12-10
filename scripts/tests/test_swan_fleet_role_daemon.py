"""Source/daemon caller binding with explicit native-service seams."""

from dataclasses import replace
import fcntl
import os
import sys
from types import SimpleNamespace
from typing import cast

import pytest

from test_swan_fleet_coordinator import InjectedDefaultDaemonGuard

import swan_fleet_private_daemon as private
import swan_fleet_service as service
from swan_fleet_gate import FleetBusy, FleetGate, FleetUnavailable
from swan_fleet_docker import ContainerObservation, APPROVED_IMAGE
import swan_fleet_coordinator as broker
import swan_fleet_launch as launch
from test_swan_fleet_service import observed, registered  # noqa: F401
from test_swan_fleet_launch import launcher  # noqa: F401
from test_swan_fleet_runtime import candidate  # noqa: F401
from test_swan_fleet_archive_binding import bound  # noqa: F401
from test_swan_fleet_policy import tree  # noqa: F401
from test_swan_fleet_account_integration import worker_for
from test_swan_fleet_coordinator import Identity, Readiness, InjectedResourceGuard, InjectedHostActivityGuard


pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux protected role integration")


def test_registry_without_daemon_policy_cannot_claim_idle(observed):
    f = observed
    missing = service.ListenerRegistry({f.role.name: f.pin})
    try:
        with pytest.raises(FleetUnavailable, match="daemon policy"):
            missing.require_idle(f.role)
    finally:
        missing.close()


def test_admission_requires_actual_private_observation(observed, monkeypatch):
    f = observed
    registered(f)
    worker = worker_for(f)
    calls = []
    def refusal(policy, *, role_baseline):
        calls.append((policy, role_baseline))
        raise FleetUnavailable("private observer reached")
    monkeypatch.setattr(private, "observe_private_daemon", refusal)
    with pytest.raises(FleetUnavailable, match="private observer reached"):
        f.registry.require(f.role, worker)
    assert calls[0][1] == worker.admission_processes()


def other_policy(profile):
    return replace(profile, docker=replace(profile.docker, socket="/run/cm-other/docker.sock",
        socket_gid=profile.docker.socket_gid + 1, unit="cm-other.service",
        cgroup="/other.slice/cm-other.service", engine_id="other-reviewed-engine",
        data_root="/var/lib/cm-other/data"), cgroup_parent="/other.slice",
        config="/etc/cm-other/daemon.json", exec_root="/run/cm-other/exec", pidfile="/run/cm-other/docker.pid")


def test_daemon_policy_map_is_copied_and_not_writable(observed):
    f = observed
    supplied = {f.role.name: f.daemon}
    registry = service.ListenerRegistry({f.role.name: f.pin}, daemon_policies=supplied)
    try:
        supplied.clear()
        assert registry._daemons is not None and registry._daemons[f.role.name] is f.daemon
        with pytest.raises(TypeError):
            cast(dict[str, private.PrivatePolicy], registry._daemons)[f.role.name] = f.daemon
    finally:
        registry.close()


@pytest.mark.parametrize("kind", ["empty", "extra", "missing", "wrong-type", "root-group"])
def test_daemon_policy_map_cannot_be_partial_or_diagnostic(observed, kind):
    f = observed
    profiles = {f.role.name: f.daemon}
    if kind == "empty": profiles.clear()
    elif kind == "extra": profiles["other"] = other_policy(f.daemon)
    elif kind == "missing": profiles = {"other": other_policy(f.daemon)}
    elif kind == "wrong-type": profiles[f.role.name] = cast(private.PrivatePolicy, {})
    else: profiles[f.role.name] = replace(f.daemon, docker=replace(f.daemon.docker, socket_gid=0))
    with pytest.raises(FleetUnavailable):
        service.ListenerRegistry({f.role.name: f.pin}, daemon_policies=profiles)


@pytest.mark.parametrize("kind", ["gid", "unit", "engine", "scope", "nested-scope", "data", "exec",
    "config", "pidfile", "socket", "nested-path", "cross-category-path"])
def test_cross_role_aliases_are_rejected_before_any_observation(observed, kind):
    f = observed
    other = other_policy(f.daemon)
    if kind in {"gid", "unit", "engine", "data", "socket"}:
        key = {"gid":"socket_gid", "unit":"unit", "engine":"engine_id", "data":"data_root", "socket":"socket"}[kind]
        other = replace(other, docker=replace(other.docker, **{key:getattr(f.daemon.docker, key)}))
    elif kind in {"scope", "nested-scope"}:
        parent = f.daemon.cgroup_parent + ("/nested.slice" if kind == "nested-scope" else "")
        other = replace(other, cgroup_parent=parent, docker=replace(other.docker, cgroup=parent + "/cm-other.service"))
    elif kind == "nested-path": other = replace(other, exec_root=f.daemon.exec_root + "/nested")
    elif kind == "cross-category-path": other = replace(other, config=f.daemon.exec_root + "/foreign.json")
    else:
        key = {"exec":"exec_root", "config":"config", "pidfile":"pidfile"}[kind]
        other = replace(other, **{key:getattr(f.daemon, key)})
    with pytest.raises(FleetUnavailable):
        service.ListenerRegistry({f.role.name:f.pin, "other":f.pin},
            daemon_policies={f.role.name:f.daemon, "other":other})
    assert f.state.daemons == []


def test_disjoint_daemon_map_is_static_policy_not_role_binding(observed):
    f = observed
    other = other_policy(f.daemon)
    registry = service.ListenerRegistry({f.role.name:f.pin, "other":f.pin},
        daemon_policies={f.role.name:f.daemon, "other":other})
    try:
        with pytest.raises(FleetUnavailable, match="protected source"):
            registry.require_idle(replace(f.role, name="other"))
        assert f.state.daemons == []
    finally:
        registry.close()


@pytest.mark.parametrize("kind", ["socket", "gid", "boot", "mount-ns", "pid-ns", "cgroup-ns",
    "role-parent", "runner-service", "runner-tree"])
def test_policy_must_match_actual_protected_launch_before_api(observed, kind):
    f = observed
    changed = f.daemon
    if kind == "socket": changed = replace(changed, docker=replace(changed.docker, socket="/run/foreign.sock"))
    elif kind == "gid": changed = replace(changed, docker=replace(changed.docker, socket_gid=f.plan.role.gid + 1))
    elif kind == "boot":
        boot = "00000000-a278-42f7-8da0-34d92e3aebcc"
        changed = replace(changed, docker=replace(changed.docker, boot_id=boot),
                          host_context=(boot, *changed.host_context[1:]))
    elif kind in {"mount-ns", "pid-ns"}:
        context = list(changed.host_context)
        context[1 if kind == "mount-ns" else 2] = (4, 112233)
        changed = replace(changed, host_context=tuple(context))
    elif kind == "cgroup-ns": changed = replace(changed, cgroup_namespace=(4, 112233))
    elif kind == "role-parent":
        changed = replace(changed, cgroup_parent="/foreign.slice",
                          docker=replace(changed.docker, cgroup="/foreign.slice/cm-role.service"))
    elif kind == "runner-service":
        changed = replace(changed, docker=replace(changed.docker, unit=f.role.unit, cgroup=f.role.cgroup))
    else: changed = replace(changed, config=f.cfg.work_root + "/daemon.json")
    registry = service.ListenerRegistry({f.role.name:f.pin}, daemon_policies={f.role.name:changed})
    try:
        with pytest.raises(FleetUnavailable): registry.require_idle(f.role)
        assert f.state.daemons == []
    finally:
        registry.close()


@pytest.mark.parametrize("state", ["created", "running", "restarting", "paused", "exited", "dead", "removing"])
def test_every_container_state_is_residue_not_idle(observed, state):
    f = observed
    result = f.state.daemon_result
    f.state.daemon_result = replace(result, docker=replace(result.docker,
        containers=(ContainerObservation("a" * 64, state, APPROVED_IMAGE),)))
    with pytest.raises(FleetBusy, match="all-state container residue"):
        f.registry.require_idle(f.role)


@pytest.mark.parametrize("kind", ["none", "false", "dict", "list-containers", "engine", "version", "config", "containerd-config"])
def test_incomplete_or_wrong_daemon_receipt_is_not_success(observed, kind):
    f = observed
    result = f.state.daemon_result
    if kind == "none": result = None
    elif kind == "false": result = False
    elif kind == "dict": result = {"docker":{"containers":[]}}
    elif kind == "list-containers": result = replace(result, docker=replace(result.docker, containers=[]))
    elif kind in {"engine", "version"}:
        key = "engine_id" if kind == "engine" else "engine_version"
        result = replace(result, docker=replace(result.docker, **{key:"foreign"}))
    else:
        key = "config_sha256" if kind == "config" else "containerd_config_sha256"
        result = replace(result, **{key:"f" * 64})
    f.state.daemon_result = result
    with pytest.raises(FleetUnavailable, match="unexpected observation"):
        f.registry.require_idle(f.role)


@pytest.mark.parametrize("admitting", [False, True])
def test_account_reconciliation_brackets_private_observer(observed, monkeypatch, admitting):
    f = observed
    registered(f)
    worker = worker_for(f)
    expected = worker.admission_processes() if admitting else (f.registry.baseline(f.role),)
    events = []
    account = service.account.require_account_baseline
    daemon = private.observe_private_daemon
    def census(*args, **kwargs):
        events.append(("account", args[1]))
        return account(*args, **kwargs)
    def observe(policy, *, role_baseline):
        events.append(("daemon", role_baseline))
        return daemon(policy, role_baseline=role_baseline)
    monkeypatch.setattr(service.account, "require_account_baseline", census)
    monkeypatch.setattr(private, "observe_private_daemon", observe)
    f.registry.require(f.role, worker) if admitting else f.registry.require_idle(f.role)
    assert events == [("account", expected), ("daemon", expected), ("account", expected)]


@pytest.mark.parametrize("fault", ["account-residue", "worker", "listener-exit", "history", "context",
    "daemon-map", "source-pin", "source"])
def test_drift_during_private_observation_never_finishes_admission(observed, monkeypatch, fault):
    f = observed
    record = registered(f)
    worker = worker_for(f)
    chain = worker.admission_processes()
    def change(policy, *, role_baseline):
        if fault == "account-residue": f.state.residue = True
        elif fault == "worker": worker.admission_processes = lambda: (replace(chain[0], starttime=99), chain[1])
        elif fault == "listener-exit": f.probe.dead.add(100)
        elif fault == "history": del f.registry._listeners[f.role.name]
        elif fault == "context": f.state.context = (f.state.context[0], (4, 222), f.state.context[2])
        elif fault == "daemon-map": f.registry._daemons = dict(f.registry._daemons)
        elif fault == "source-pin": f.registry._policies = {f.role.name:replace(f.pin, sha256="f" * 64)}
        else:
            monkeypatch.setattr(launch.runtime, "inspect_runtime_layout",
                lambda *args, **kwargs: (_ for _ in ()).throw(FleetUnavailable("late runtime source drift")))
        return f.state.daemon_result
    monkeypatch.setattr(private, "observe_private_daemon", change)
    try:
        with pytest.raises(FleetBusy if fault == "account-residue" else FleetUnavailable):
            f.registry.require(f.role, worker)
    finally:
        f.registry._listeners[f.role.name] = record


@pytest.mark.parametrize("failure", [FleetBusy("private live residue"), FleetUnavailable("private visibility lost")])
def test_borrowed_private_failure_identity_is_preserved(observed, monkeypatch, failure):
    f = observed
    def refuse(*args, **kwargs): raise failure
    monkeypatch.setattr(private, "observe_private_daemon", refuse)
    with pytest.raises(type(failure)) as caught:
        f.registry.require_idle(f.role)
    assert caught.value is failure


@pytest.mark.parametrize("state", ["empty", "retained", "dead"])
def test_idle_passes_only_the_original_live_listener_to_private_census(observed, state):
    f = observed
    if state != "empty": registered(f)
    if state == "dead": f.probe.dead.add(100)
    f.registry.require_idle(f.role)
    expected = (f.registry.baseline(f.role),) if state == "retained" else ()
    assert f.state.daemons == [(f.daemon, expected)]
    assert f.state.census[-2:] == [(f.role.uid, expected, f.state.context)] * 2


def test_late_private_activity_cannot_skip_the_second_account_census(observed, monkeypatch):
    f = observed
    calls = []
    def account(uid, expected, **kwargs):
        calls.append(expected)
        if len(calls) == 2: return False
    monkeypatch.setattr(service.account, "require_account_baseline", account)
    with pytest.raises(FleetUnavailable, match="unexpected value"):
        f.registry.require_idle(f.role)
    assert len(calls) == 2 and len(f.state.daemons) == 1


@pytest.fixture
def role_fleet(observed, tmp_path, monkeypatch):
    """Real file locks/protected fixture files; explicit service, account and daemon seams."""
    f = observed
    registered(f)
    chain = worker_for(f).admission_processes()
    monkeypatch.setattr(os, "geteuid", os.getuid)
    monkeypatch.setattr(service, "os", SimpleNamespace(geteuid=lambda: 0))
    class Worker(Identity):
        def admission_processes(self):
            if self.closed or self.admission_finished:
                raise FleetUnavailable("original Worker chain was already handed off")
            return chain
    worker, host = Worker(200), Readiness()
    root = tmp_path / "role-daemon-gate"
    FleetGate.initialize(root, owner_uid=os.getuid())
    with FleetGate(root, owner_uid=os.getuid()) as gate:
        coordinator = broker.FleetCoordinator(gate, [f.role], host, owner_uid=os.getuid(),
            listener_registry=f.registry, resource_guard=InjectedResourceGuard(),
            host_activity_guard=InjectedHostActivityGuard(), default_daemon_guard=InjectedDefaultDaemonGuard(), authenticate=lambda *args, **kwargs: worker)
        try:
            yield SimpleNamespace(f=f, coordinator=coordinator, gate=gate, host=host, worker=worker,
                peer=broker.Peer(200, f.role.uid, f.plan.role.gid, -1),
                operator=broker.Peer(os.getpid(), os.getuid(), os.getgid(), -1))
        finally:
            coordinator.close()


def test_concrete_private_caller_runs_under_original_admission_lease(role_fleet, monkeypatch):
    r = role_fleet
    r.coordinator.dispatch(r.operator, {"action":"resume"})
    original = private.observe_private_daemon
    calls = []
    def observe(profile, *, role_baseline):
        for name in ("transition.lock", "work.lock"):
            with (r.gate.root / name).open("rb") as lock:
                with pytest.raises(BlockingIOError):
                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not r.worker.admission_finished
        assert role_baseline == r.worker.admission_processes()
        calls.append(role_baseline)
        return original(profile, role_baseline=role_baseline)
    monkeypatch.setattr(private, "observe_private_daemon", observe)
    r.coordinator.dispatch(r.peer, {"action":"ci-pre-main"})
    assert len(calls) == 2 and r.worker.admission_finished and r.gate.status()["leased"]


@pytest.mark.parametrize("method", ["before-ci", "after-ci", "work", "after-work", "resume"])
@pytest.mark.parametrize("failure", ["busy", "unknown", "late-account"])
def test_private_prerequisite_failure_retains_real_gate_protection(role_fleet, monkeypatch, method, failure):
    r = role_fleet
    if method in {"before-ci", "after-ci"}:
        r.coordinator.dispatch(r.operator, {"action":"resume"})
    if method == "after-ci":
        r.coordinator.dispatch(r.peer, {"action":"ci-pre-main"})
        r.worker.alive = False
    elif method == "after-work":
        r.coordinator.dispatch(r.operator, {"action":"work", "argv":["true"]})
        r.host.work.alive = False
    def refuse(*args, **kwargs):
        if failure == "busy": raise FleetBusy("private residue")
        if failure == "unknown": raise FleetUnavailable("private identity lost")
        r.f.state.residue = True
        return r.f.state.daemon_result
    monkeypatch.setattr(private, "observe_private_daemon", refuse)
    def action():
        if method in {"after-ci", "after-work"}: r.coordinator.poll()
        elif method == "before-ci": r.coordinator.dispatch(r.peer, {"action":"ci-pre-main"})
        elif method == "work": r.coordinator.dispatch(r.operator, {"action":"work", "argv":["true"]})
        else: r.coordinator.dispatch(r.operator, {"action":"resume"})
    if method in {"after-ci", "after-work"} and failure != "unknown": action()
    else:
        with pytest.raises(FleetUnavailable if failure == "unknown" else FleetBusy): action()
    assert r.gate.status()["leased"] is (method in {"after-ci", "after-work"})
    if failure == "unknown": assert r.coordinator.fatal and r.gate.status()["drained"]
    if method == "after-ci": assert not r.worker.closed and r.f.role.name in r.coordinator.jobs
    elif method == "after-work": assert not r.host.work.closed and r.coordinator.work is not None
    elif method == "before-ci": assert not r.worker.admission_finished
    elif method == "work": assert r.coordinator.work is None


def test_completed_role_cleanup_does_not_census_other_active_role_daemon(role_fleet, monkeypatch):
    r = role_fleet
    r.coordinator.dispatch(r.operator, {"action":"resume"})
    r.coordinator.dispatch(r.peer, {"action":"ci-pre-main"})
    r.worker.alive = False
    calls = []
    original = private.observe_private_daemon
    def observe(profile, *, role_baseline):
        calls.append(profile)
        assert profile is r.f.daemon
        return original(profile, role_baseline=role_baseline)
    # The other authentication/resource profile is injected, but its live
    # Worker lifetime and separate kernel SH lease really remain retained.
    other_role = SimpleNamespace(name="other-active", uid=2002)
    other_worker = Identity(201)
    other_lease = r.gate.admit_ci(lambda: None)
    r.coordinator.roles[2002] = other_role
    r.coordinator.jobs[other_role.name] = broker.ActiveLease(other_lease, other_worker, other_role)
    monkeypatch.setattr(private, "observe_private_daemon", observe)
    r.coordinator.poll()
    assert calls == [r.f.daemon, r.f.daemon]
    assert r.worker.closed and r.gate.status()["leased"]
    assert not other_worker.closed and other_worker.alive and other_role.name in r.coordinator.jobs
