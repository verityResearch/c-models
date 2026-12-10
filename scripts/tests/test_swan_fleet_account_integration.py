"""Concrete account/provenance connection; positive privileged context is injected."""

from dataclasses import replace
import os
import sys
from types import SimpleNamespace

import pytest

from test_swan_fleet_coordinator import InjectedDefaultDaemonGuard

from swan_fleet_gate import FleetBusy, FleetGate, FleetUnavailable
import swan_fleet_service as service
import swan_fleet_launch as launch
import swan_fleet_coordinator as broker
from test_swan_fleet_service import observed, registered  # noqa: F401
from test_swan_fleet_launch import launcher  # noqa: F401
from test_swan_fleet_runtime import candidate  # noqa: F401
from test_swan_fleet_archive_binding import bound  # noqa: F401
from test_swan_fleet_policy import tree  # noqa: F401
from test_swan_fleet_coordinator import (  # noqa: F401
    fleet, Identity, Readiness, InjectedListenerRegistry, InjectedResourceGuard, InjectedHostActivityGuard,
)

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux fleet account integration")


def worker_for(f):
    listener = f.registry.baseline(f.role)
    worker = replace(listener, pid=200, ppid=listener.pid, starttime=2000)
    return SimpleNamespace(pid=200, admission_processes=lambda: (worker, listener))


def test_pre_main_requires_complete_authenticated_account_census(observed):
    f = observed
    registered(f)
    worker = worker_for(f)
    f.state.census.clear()
    f.registry.require(f.role, worker)
    assert f.state.census == [(f.role.uid, worker.admission_processes(), f.state.context)] * 2


def test_pre_main_stray_account_process_cannot_pass_provenance(observed):
    f = observed
    registered(f)
    worker = worker_for(f)
    f.state.residue = True
    with pytest.raises(FleetBusy):
        f.registry.require(f.role, worker)


def test_source_context_preserves_account_failure_identity(observed, monkeypatch):
    f = observed
    registered(f)
    worker = worker_for(f)
    failure = FleetUnavailable("actual account visibility lost")
    def refused(*args, **kwargs):
        raise failure
    monkeypatch.setattr(service.account, "require_account_baseline", refused)
    with pytest.raises(FleetUnavailable) as caught:
        f.registry.require(f.role, worker)
    assert caught.value is failure


@pytest.mark.parametrize("registered_listener", [False, True])
def test_idle_uses_only_retained_listener_or_empty_baseline(observed, registered_listener):
    f = observed
    if registered_listener:
        registered(f)
    f.state.census.clear()
    f.registry.require_idle(f.role)
    expected = (f.registry.baseline(f.role),) if registered_listener else ()
    assert f.state.census == [(f.role.uid, expected, f.state.context)] * 2


def test_dead_listener_is_not_adopted_or_exempted_from_census(observed):
    f = observed
    record = registered(f)
    f.probe.dead.add(100)
    f.state.census.clear()
    f.registry.require_idle(f.role)
    assert f.state.census == [(f.role.uid, (), f.state.context)] * 2
    assert not record._closed  # Observer borrows original lifetime, never retires it.
    f.state.residue = True
    with pytest.raises(FleetBusy):
        f.registry.require_idle(f.role)


def test_idle_residue_retains_completed_worker_lease(fleet):
    coordinator, gate, host, identities, peer, operator = fleet
    coordinator.dispatch(operator, {"action": "resume"})
    coordinator.dispatch(peer, {"action": "ci-pre-main"})
    identities["a"].alive = False
    def residue(role):
        raise FleetBusy("escaped role-account descendant")
    coordinator.listener_registry.require_idle = residue
    coordinator.poll()
    assert "a" in coordinator.jobs and gate.status()["leased"]
    assert not identities["a"].closed and coordinator.fatal is None


@pytest.mark.parametrize("value", [False, True, 0, 1, "ok", {}, []])
@pytest.mark.parametrize("method", ["idle", "ci"])
def test_account_census_requires_exact_none_success(observed, monkeypatch, value, method):
    f = observed
    registered(f)
    worker = worker_for(f)
    monkeypatch.setattr(service.account, "require_account_baseline", lambda *args, **kwargs: value)
    with pytest.raises(FleetUnavailable, match="unexpected value"):
        f.registry.require_idle(f.role) if method == "idle" else f.registry.require(f.role, worker)


@pytest.mark.parametrize("fault", ["context", "listener-exit", "record", "source", "worker-chain"])
def test_late_reconciliation_drift_never_returns_success(observed, monkeypatch, fault):
    f = observed
    record = registered(f)
    worker = worker_for(f)
    original_chain = worker.admission_processes()
    def changed(*args, **kwargs):
        if fault == "context": f.state.context = (f.state.context[0], (4, 1234), f.state.context[2])
        elif fault == "listener-exit": f.probe.dead.add(100)
        elif fault == "record": del f.registry._listeners[f.role.name]
        elif fault == "source":
            monkeypatch.setattr(launch.runtime, "inspect_runtime_layout", lambda *args, **kwargs:
                                (_ for _ in ()).throw(FleetUnavailable("late source changed")))
        else: worker.admission_processes = lambda: (replace(original_chain[0], starttime=9), original_chain[1])
    monkeypatch.setattr(service.account, "require_account_baseline", changed)
    try:
        with pytest.raises(FleetUnavailable):
            f.registry.require(f.role, worker)
    finally:
        f.registry._listeners[f.role.name] = record  # Fixture owns/cleans this held descriptor.


@pytest.mark.parametrize("fault", ["uid", "unit", "worker_sha256", "missing-history", "pending-exec", "unknown-live"])
def test_no_source_or_lifetime_substitution(observed, fault):
    f = observed
    if fault == "pending-exec":
        f.registry.prepare(f.root_peer, f.role)
        f.registry.register(f.peer, f.role)
    else:
        registered(f)
    role = f.role
    if fault == "uid": role = replace(role, uid=9999)
    elif fault == "unit": role = replace(role, unit="foreign.service")
    elif fault == "worker_sha256": role = replace(role, worker_sha256="f" * 64)
    elif fault == "missing-history":
        restarted = service.ListenerRegistry({role.name: f.pin}, daemon_policies={role.name: f.daemon})
        try:
            f.state.residue = True
            with pytest.raises(FleetBusy): restarted.require_idle(role)
            assert not restarted._listeners
        finally:
            restarted.close()
        return
    elif fault == "unknown-live": f.probe.unknown = True
    with pytest.raises(FleetUnavailable): f.registry.require_idle(role)


def test_unprivileged_account_integration_refuses_before_source_read(observed, monkeypatch):
    f = observed
    monkeypatch.setattr(service.os, "geteuid", lambda: 1000)
    monkeypatch.setattr(launch, "_prepared", lambda *args: pytest.fail("source accessed"))
    with pytest.raises(FleetUnavailable, match="root broker"):
        f.registry.require_idle(f.role)


@pytest.mark.parametrize("action", ["resume", "work", "after-ci", "after-work"])
@pytest.mark.parametrize("fault", ["busy", "unknown", "false"])
def test_idle_transition_refusal_preserves_protection(fleet, action, fault):
    coordinator, gate, host, identities, peer, operator = fleet
    if action == "after-ci":
        coordinator.dispatch(operator, {"action": "resume"})
        coordinator.dispatch(peer, {"action": "ci-pre-main"})
        identities["a"].alive = False
    elif action == "after-work":
        coordinator.dispatch(operator, {"action": "work", "argv": ["true"]})
        host.work.alive = False
    def refused(role):
        if fault == "busy": raise FleetBusy("known residue")
        if fault == "unknown": raise FleetUnavailable("unknown census")
        return False
    coordinator.listener_registry.require_idle = refused
    def run():
        if action.startswith("after-"): coordinator.poll()
        else: coordinator.dispatch(operator, {"action": action, **({"argv": ["true"]} if action == "work" else {})})
    if fault == "busy" and action.startswith("after-"):
        run()
    else:
        with pytest.raises(FleetBusy if fault == "busy" else FleetUnavailable): run()
    assert gate.status()["leased"] is action.startswith("after-")
    assert (coordinator.fatal is None) is (fault == "busy")
    if fault != "busy": assert gate.status()["drained"]
    if action == "after-ci": assert not identities["a"].closed
    elif action == "after-work": assert not host.work.closed


def test_completed_role_does_not_require_other_active_role_idle(fleet):
    coordinator, gate, _host, identities, peer, operator = fleet
    coordinator.dispatch(operator, {"action": "resume"})
    coordinator.dispatch(peer, {"action": "ci-pre-main"})
    coordinator.dispatch(broker.Peer(124, 2002, 2002, -1), {"action": "ci-pre-main"})
    identities["a"].alive = False
    seen = []
    def idle(role):
        seen.append(role.name)
        if role.name != "a": raise FleetBusy("other role legitimately active")
    coordinator.listener_registry.require_idle = idle
    coordinator.poll()
    assert seen == ["a", "a"] and list(coordinator.jobs) == ["b"]
    assert identities["a"].closed and identities["b"].alive
    assert gate.status()["leased"]


def test_late_idle_residue_after_remaining_cleanup_keeps_lease(fleet):
    coordinator, gate, host, identities, peer, operator = fleet
    coordinator.dispatch(operator, {"action": "resume"})
    coordinator.dispatch(peer, {"action": "ci-pre-main"})
    identities["a"].alive = False
    after_cleanup = []
    host.after_ci = lambda *args: after_cleanup.append(True)
    def idle(role):
        if after_cleanup: raise FleetBusy("late escaped descendant")
    coordinator.listener_registry.require_idle = idle
    coordinator.poll()
    assert after_cleanup == [True] and gate.status()["leased"]
    assert not identities["a"].closed and "a" in coordinator.jobs


@pytest.mark.parametrize("fault", ["busy", "unknown", "missing"])
def test_startup_requires_account_reconciliation_before_remaining_readiness(tmp_path, fault):
    root = tmp_path / "gate"
    FleetGate.initialize(root, owner_uid=os.getuid())
    host, registry = Readiness(), InjectedListenerRegistry()
    def refused(role):
        if fault == "busy": raise FleetBusy("old account processes")
        raise FleetUnavailable("unknown account state")
    setattr(registry, "require_idle", None if fault == "missing" else refused)
    with FleetGate(root, owner_uid=os.getuid()) as gate:
        def construct():
            return broker.FleetCoordinator(gate, [SimpleNamespace(name="a", uid=2001)], host,
                owner_uid=os.getuid(), listener_registry=registry, resource_guard=InjectedResourceGuard(),
                host_activity_guard=InjectedHostActivityGuard(), default_daemon_guard=InjectedDefaultDaemonGuard())
        if fault == "busy":
            coordinator = construct()
            try:
                assert coordinator.fatal is None and gate.status()["drained"]
            finally:
                coordinator.close()
        else:
            with pytest.raises(FleetUnavailable): construct()
        assert host.calls == [] and not gate.status()["leased"]


def test_concrete_registry_source_checks_compose_with_real_gate_leases(observed, tmp_path, monkeypatch):
    """Actual pinned fixture files and flocks; service/process/account context is injected."""
    f = observed
    registered(f)
    chain = worker_for(f).admission_processes()
    # Separate the explicit root-observer seam from the actual ordinary-user gate.
    monkeypatch.setattr(os, "geteuid", os.getuid)
    monkeypatch.setattr(service, "os", SimpleNamespace(geteuid=lambda: 0))
    class Worker(Identity):
        def admission_processes(self):
            if self.closed or self.admission_finished: raise FleetUnavailable("chain handed off")
            return chain
    worker, host = Worker(200), Readiness()
    root = tmp_path / "concrete-gate"
    FleetGate.initialize(root, owner_uid=os.getuid())
    with FleetGate(root, owner_uid=os.getuid()) as gate:
        coordinator = broker.FleetCoordinator(gate, [f.role], host, owner_uid=os.getuid(),
            listener_registry=f.registry, resource_guard=InjectedResourceGuard(),
            host_activity_guard=InjectedHostActivityGuard(), default_daemon_guard=InjectedDefaultDaemonGuard(),
            authenticate=lambda *args, **kwargs: worker)
        try:
            operator = broker.Peer(os.getpid(), os.getuid(), os.getgid(), -1)
            coordinator.dispatch(operator, {"action": "resume"})
            f.state.census.clear()
            coordinator.dispatch(broker.Peer(200, f.role.uid, f.plan.role.gid, -1), {"action": "ci-pre-main"})
            assert f.state.census == [(f.role.uid, chain, f.state.context)] * 4
            assert worker.admission_finished and gate.status()["leased"]
            worker.alive, f.state.residue = False, True
            coordinator.poll()
            assert gate.status()["leased"] and not worker.closed
            f.state.residue = False
            coordinator.poll()
            assert not gate.status()["leased"] and worker.closed
        finally:
            coordinator.close()
