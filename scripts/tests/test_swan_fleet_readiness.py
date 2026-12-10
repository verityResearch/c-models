"""Resource/lifecycle composition; native host and service context stay explicit seams."""

import os
import sys
import fcntl
from types import SimpleNamespace

import pytest

from test_swan_fleet_coordinator import InjectedDefaultDaemonGuard

from swan_fleet_coordinator import FleetCoordinator, Peer
from swan_fleet_gate import FleetGate, FleetUnavailable
import swan_fleet_cgroups as groups
import swan_fleet_resources as resources
from test_swan_fleet_coordinator import (  # noqa: F401
    fleet, Readiness, Identity, InjectedListenerRegistry, InjectedResourceGuard, InjectedHostActivityGuard,
)
from test_swan_fleet_cgroups import scope  # noqa: F401
from test_swan_fleet_resources import fleet_resources, configured_roles  # noqa: F401

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux fleet lifecycle")


@pytest.mark.parametrize("method", ["before_ci", "before_work", "before_resume", "after_ci", "after_work"])
@pytest.mark.parametrize("value", [False, True, 0, "ok", {}, []])
def test_non_none_readiness_result_cannot_admit_or_release(fleet, method, value):
    coordinator, gate, host, identities, peer, operator = fleet
    if method in {"before_ci", "after_ci"}:
        coordinator.dispatch(operator, {"action": "resume"})
    if method == "after_ci":
        coordinator.dispatch(peer, {"action": "ci-pre-main"})
        identities["a"].alive = False
    elif method == "after_work":
        coordinator.dispatch(operator, {"action": "work", "argv": ["true"]})
        host.work.alive = False
    setattr(host, method, lambda *args: value)
    with pytest.raises(FleetUnavailable, match="unexpected value"):
        if method.startswith("after_"):
            coordinator.poll()
        elif method == "before_ci":
            coordinator.dispatch(peer, {"action": "ci-pre-main"})
        elif method == "before_work":
            coordinator.dispatch(operator, {"action": "work", "argv": ["true"]})
        else:
            coordinator.dispatch(operator, {"action": "resume"})
    assert coordinator.fatal and gate.status()["drained"]
    assert gate.status()["leased"] is method.startswith("after_")
    if method == "after_ci":
        assert not identities["a"].closed and "a" in coordinator.jobs
    elif method == "after_work":
        assert not host.work.closed and coordinator.work is not None
    elif method == "before_work":
        assert coordinator.work is None and not any(isinstance(x, tuple) for x in host.calls)


def test_coordinator_requires_resource_guard_without_default_success(tmp_path):
    root = tmp_path / "gate"
    FleetGate.initialize(root, owner_uid=os.getuid())
    coordinator = None
    with FleetGate(root, owner_uid=os.getuid()) as gate:
        try:
            with pytest.raises(FleetUnavailable, match="resource guard"):
                coordinator = FleetCoordinator(gate, [SimpleNamespace(name="a", uid=2001)],
                    Readiness(), owner_uid=os.getuid(), listener_registry=InjectedListenerRegistry())
        finally:
            if coordinator is not None:
                coordinator.close()


@pytest.mark.parametrize("target", ["startup", "resources"])
@pytest.mark.parametrize("value", [False, True, 0, "ok", {}, []])
def test_constructor_rejects_non_none_startup_or_resource_results(tmp_path, target, value):
    root = tmp_path / "gate"
    FleetGate.initialize(root, owner_uid=os.getuid())
    host, guard = Readiness(), InjectedResourceGuard()
    if target == "startup": host.startup = lambda: value
    else: guard.require_roles = lambda roles: value
    with FleetGate(root, owner_uid=os.getuid()) as gate:
        with pytest.raises(FleetUnavailable, match="unexpected value"):
            FleetCoordinator(gate, [], host, owner_uid=os.getuid(), resource_guard=guard,
                             host_activity_guard=InjectedHostActivityGuard(), default_daemon_guard=InjectedDefaultDaemonGuard())
        assert gate.status()["drained"] and not gate.status()["leased"]


@pytest.fixture
def resource_fleet(fleet_resources, tmp_path):
    """Concrete module/FDs/flocks; synthetic root mounts, host, processes and Listener."""
    root = tmp_path / "gate"
    FleetGate.initialize(root, owner_uid=os.getuid())
    roles = configured_roles(fleet_resources)
    host, identities = Readiness(), {}
    def authenticate(pid, uid, gid, role, *, peer_pidfd):
        worker = Identity(pid)
        identities[role.name] = worker
        return worker
    with resources.FleetResourceGuard(fleet_resources) as guard, FleetGate(root, owner_uid=os.getuid()) as gate:
        coordinator = FleetCoordinator(gate, roles, host, owner_uid=os.getuid(),
            authenticate=authenticate, listener_registry=InjectedListenerRegistry(), resource_guard=guard,
            host_activity_guard=InjectedHostActivityGuard(), default_daemon_guard=InjectedDefaultDaemonGuard())
        peer = Peer(123, roles[0].uid, roles[0].uid, -1)
        operator = Peer(os.getpid(), os.getuid(), os.getgid(), -1)
        try:
            yield coordinator, gate, host, identities, peer, operator, guard
        finally:
            coordinator.close()
            assert not guard._closed  # Guard is borrowed, not closed by coordinator.
            for fd in guard._fds:
                os.fstat(fd)


def test_concrete_resource_checks_bracket_admission_inside_real_gate_locks(resource_fleet, monkeypatch):
    coordinator, gate, host, identities, peer, operator, guard = resource_fleet
    coordinator.dispatch(operator, {"action": "resume"})
    events = []
    original = guard.require_roles
    def checked(roles):
        for name in ("transition.lock", "work.lock"):
            with (gate.root / name).open("rb") as lock:
                with pytest.raises(BlockingIOError):
                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not identities["a"].admission_finished
        original(roles)
        events.append("resources")
    def before(role, worker):
        events.append("readiness")
    monkeypatch.setattr(guard, "require_roles", checked)
    host.before_ci = before
    coordinator.dispatch(peer, {"action": "ci-pre-main"})
    assert events == ["resources", "readiness", "resources"]
    assert identities["a"].admission_finished and gate.status()["leased"]


@pytest.mark.parametrize("method", ["before_ci", "before_work", "before_resume", "after_ci", "after_work"])
def test_real_resource_drift_during_readiness_never_accepts_or_releases(resource_fleet, method):
    coordinator, gate, host, identities, peer, operator, _guard = resource_fleet
    if method in {"before_ci", "after_ci"}:
        coordinator.dispatch(operator, {"action": "resume"})
    if method == "after_ci":
        coordinator.dispatch(peer, {"action": "ci-pre-main"})
        identities["a"].alive = False
    elif method == "after_work":
        coordinator.dispatch(operator, {"action": "work", "argv": ["true"]})
        host.work.alive = False
    def drift(*args):
        (groups._ROOT / "compute.slice/a.slice/memory.max").write_bytes(b"max\n")
    setattr(host, method, drift)
    with pytest.raises(FleetUnavailable, match="actual resource limits"):
        if method.startswith("after_"): coordinator.poll()
        elif method == "before_ci": coordinator.dispatch(peer, {"action": "ci-pre-main"})
        elif method == "before_work": coordinator.dispatch(operator, {"action": "work", "argv": ["true"]})
        else: coordinator.dispatch(operator, {"action": "resume"})
    assert coordinator.fatal and gate.status()["drained"]
    assert gate.status()["leased"] is method.startswith("after_")
    if method == "after_ci": assert not identities["a"].closed
    elif method == "after_work": assert not host.work.closed
    elif method == "before_ci": assert not identities["a"].admission_finished


@pytest.mark.parametrize("kind", ["ci", "work"])
def test_live_poll_checks_resources_without_releasing_or_killing_work(resource_fleet, kind):
    coordinator, gate, host, identities, peer, operator, _guard = resource_fleet
    if kind == "ci":
        coordinator.dispatch(operator, {"action": "resume"})
        coordinator.dispatch(peer, {"action": "ci-pre-main"})
        lifetime = identities["a"]
    else:
        coordinator.dispatch(operator, {"action": "work", "argv": ["true"]})
        lifetime = host.work
    (groups._ROOT / "control.slice/cpu.max").write_bytes(b"max 100000\n")
    with pytest.raises(FleetUnavailable, match="actual resource limits"): coordinator.poll()
    assert coordinator.fatal and gate.status() == {"drained": True, "leased": True}
    assert lifetime.alive and not lifetime.closed


def test_post_launch_resource_failure_retains_the_actual_returned_lifetime(resource_fleet):
    coordinator, gate, host, _identities, _peer, operator, _guard = resource_fleet
    def launch(argv):
        (groups._ROOT / "compute.slice/pids.max").write_bytes(b"max\n")
        return host.work
    host.launch_work = launch
    with pytest.raises(FleetUnavailable, match="actual resource limits"):
        coordinator.dispatch(operator, {"action": "work", "argv": ["true"]})
    assert coordinator.work.identity is host.work and not host.work.closed
    assert coordinator.fatal and gate.status() == {"drained": True, "leased": True}
