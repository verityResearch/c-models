"""Lifecycle orchestration over real kernel leases; host readiness is injected."""

import os
import socket
import subprocess
import sys
import threading
import json
import fcntl
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from swan_fleet_gate import FleetBusy, FleetGate, FleetUnavailable
from swan_fleet_coordinator import FleetCoordinator, Peer, read_request, socket_peer
import swan_fleet_coordinator as coordinator_module

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="fleet broker requires Linux pidfds")


def test_socket_pidfd_uses_the_calling_threads_descriptor_table(monkeypatch):
    original = Path.read_text
    paths = []

    def read(path, *args, **kwargs):
        paths.append(str(path))
        return original(path, *args, **kwargs)

    left, right = socket.socketpair()
    try:
        with monkeypatch.context() as patch:
            patch.setattr(Path, "read_text", read)
            with socket_peer(left) as peer:
                expected = f"/proc/thread-self/fdinfo/{peer.pidfd}"
        assert paths == [expected]
    finally:
        left.close()
        right.close()


class Identity:
    def __init__(self, pid=123):
        self.pid = pid
        self.starttime = 12345
        self.boot_id = "boot"
        self.invocation_id = "invocation"
        self.alive = True
        self.closed = False
        self.admission_finished = False

    def is_alive(self):
        return self.alive

    def close(self):
        self.closed = True

    def finish_admission(self):
        assert not self.closed and not self.admission_finished
        self.admission_finished = True


class Readiness:
    def __init__(self):
        self.residue = False
        self.work = Identity(456)
        self.calls = []

    def startup(self):
        self.calls.append("startup")

    def before_ci(self, role, identity):
        self.calls.append(("ci", role.name, identity.pid))

    def after_ci(self, role, identity):
        if self.residue:
            raise FleetBusy("container/descendant residue")

    def before_work(self):
        self.calls.append("before-work")

    def launch_work(self, argv):
        self.calls.append(("launch", tuple(argv)))
        return self.work

    def after_work(self, identity):
        if self.residue:
            raise FleetBusy("work scope residue")

    def finish_work(self, identity):
        pass  # Explicit test seam; production finalization stops only owned empty work.

    def before_resume(self):
        if self.residue:
            raise FleetBusy("startup orphan residue")

    def drain_admission(self, coordinator):
        pass  # Explicit label seam; no native API mutation in coordinator fixtures.

    def resume_admission(self, coordinator):
        coordinator.gate.resume(lambda: coordinator._idle_ready(self.before_resume))


class InjectedListenerRegistry:
    """Explicit test seam, not native service provenance."""

    def __init__(self):
        self.calls = []
        self.closed = False

    def prepare(self, peer, role):
        self.calls.append(("prepare", peer.pid, role.name))

    def register(self, peer, role):
        self.calls.append(("register", peer.pid, role.name))

    def require(self, role, worker):
        self.calls.append(("require", role.name, worker.pid))

    def require_idle(self, role):
        """Explicit account seam; this fixture does not certify native idle state."""

    def close(self):
        self.closed = True


class InjectedHostActivityGuard:
    """Explicit idle seam; lifecycle tests do not certify native host activity."""

    def require_idle(self):
        pass


class InjectedDefaultDaemonGuard:
    """Explicit default-Docker seam; not native daemon or registry evidence."""

    def require_idle(self, registry, roles):
        pass


class InjectedResourceGuard:
    """Explicit resource seam; lifecycle tests do not certify native limits."""

    def __init__(self):
        self.calls = []

    def require_roles(self, roles):
        self.calls.append(tuple(role.name for role in roles))


@pytest.fixture
def fleet(tmp_path):
    root = tmp_path / "gate"
    FleetGate.initialize(root, owner_uid=os.getuid())
    gate = FleetGate(root, owner_uid=os.getuid())
    host = Readiness()
    identities = {}
    roles = [SimpleNamespace(name="a", uid=2001), SimpleNamespace(name="b", uid=2002)]

    def authenticate(pid, uid, gid, role, *, peer_pidfd):
        assert uid == role.uid
        candidate = Identity(pid)
        if role.name not in identities or identities[role.name].closed:
            identities[role.name] = candidate
        return candidate

    coordinator = FleetCoordinator(gate, roles, host, authenticate=authenticate,
                                   owner_uid=os.getuid(), listener_registry=InjectedListenerRegistry(),
                                   resource_guard=InjectedResourceGuard(),
                                   host_activity_guard=InjectedHostActivityGuard(), default_daemon_guard=InjectedDefaultDaemonGuard())
    peer = Peer(123, 2001, 2001, -1)  # Injected identity; transport tests use real credentials.
    operator = Peer(os.getpid(), os.getuid(), os.getgid(), -1)
    yield coordinator, gate, host, identities, peer, operator
    coordinator.close()
    gate.close()


def test_ci_roles_require_a_listener_provenance_registry(tmp_path):
    root = tmp_path / "gate"
    FleetGate.initialize(root, owner_uid=os.getuid())
    coordinator = None
    with FleetGate(root, owner_uid=os.getuid()) as gate:
        try:
            with pytest.raises(FleetUnavailable, match="listener provenance"):
                coordinator = FleetCoordinator(gate, [SimpleNamespace(name="a", uid=2001)],
                                               Readiness(), owner_uid=os.getuid())
        finally:
            if coordinator is not None:
                coordinator.close()


def test_preparation_and_launch_register_history_without_acquiring_a_ci_lease(fleet):
    coordinator, gate, host, identities, peer, operator = fleet
    registry = coordinator.listener_registry
    assert coordinator.dispatch(operator, {"action": "listener-prepare", "role": "a"}) == {"accepted": True}
    assert coordinator.dispatch(peer, {"action": "listener-launch"}) == {"accepted": True}
    assert registry.calls == [("prepare", operator.pid, "a"), ("register", peer.pid, "a")]
    assert host.calls == ["startup"] and not identities and not coordinator.jobs
    assert gate.status()["drained"] and not gate.status()["leased"]


@pytest.mark.parametrize("action,operator_peer", [("listener-prepare", False), ("listener-launch", True)])
def test_only_the_correct_service_phase_credentials_can_register(fleet, action, operator_peer):
    coordinator, gate, _, _, peer, operator = fleet
    request = {"action": action}
    if action == "listener-prepare": request["role"] = "a"
    with pytest.raises(PermissionError):
        coordinator.dispatch(operator if operator_peer else peer, request)
    assert coordinator.listener_registry.calls == [] and not gate.status()["leased"]


@pytest.mark.parametrize("payload", [
    {"action": "listener-prepare"}, {"action": "listener-prepare", "role": "unknown"},
    {"action": "listener-prepare", "role": []}, {"action": "listener-prepare", "role": "a", "pid": 1},
    {"action": "listener-launch", "role": "a"}, {"action": "listener-launch", "policy": "/evil"},
])
def test_launch_protocol_cannot_supply_peer_policy_or_extra_identity_fields(fleet, payload):
    coordinator, gate, _, _, peer, operator = fleet
    with pytest.raises(ValueError):
        coordinator.dispatch(operator if payload["action"] == "listener-prepare" else peer, payload)
    assert coordinator.listener_registry.calls == [] and not gate.status()["leased"]


@pytest.mark.parametrize("method", ["prepare", "register", "require"])
@pytest.mark.parametrize("value", [False, True, 0, "ok"])
def test_provenance_callback_cannot_return_a_value_instead_of_proving_its_contract(fleet, method, value):
    coordinator, gate, _, identities, peer, operator = fleet
    setattr(coordinator.listener_registry, method, lambda *args: value)
    coordinator.dispatch(operator, {"action": "resume"})
    action = {"prepare": "listener-prepare", "register": "listener-launch", "require": "ci-pre-main"}[method]
    request = {"action": action}
    if method == "prepare": request["role"] = "a"
    with pytest.raises(FleetUnavailable, match="unexpected value"):
        coordinator.dispatch(operator if method == "prepare" else peer, request)
    assert coordinator.fatal and gate.status()["drained"] and not gate.status()["leased"]
    if method == "require":
        assert identities["a"].closed and not identities["a"].admission_finished


@pytest.mark.parametrize("failure_check", [1, 2])
def test_missing_or_changed_provenance_never_finishes_worker_admission(fleet, failure_check):
    coordinator, gate, host, identities, peer, operator = fleet
    count = 0
    def require(role, worker):
        nonlocal count
        count += 1
        if count == failure_check:
            raise FleetUnavailable("retained Listener missing or changed")
    coordinator.listener_registry.require = require
    coordinator.dispatch(operator, {"action": "resume"})
    with pytest.raises(FleetUnavailable): coordinator.dispatch(peer, {"action": "ci-pre-main"})
    assert count == failure_check
    assert sum(isinstance(call, tuple) and call[0] == "ci" for call in host.calls) == failure_check - 1
    assert identities["a"].closed and not identities["a"].admission_finished
    assert coordinator.fatal and gate.status()["drained"] and not gate.status()["leased"]


@pytest.mark.parametrize("action", ["listener-prepare", "listener-launch"])
def test_lost_launch_ack_retains_registered_history(fleet, monkeypatch, action):
    """Transport and phase peer are injected; production dispatch/lost-send behavior is real."""
    from contextlib import contextmanager
    coordinator, gate, _, _, peer, operator = fleet
    @contextmanager
    def kernel_peer(connection):
        yield operator if action == "listener-prepare" else peer
    request = {"action": action}
    if action == "listener-prepare": request["role"] = "a"
    monkeypatch.setattr(coordinator_module, "socket_peer", kernel_peer)
    monkeypatch.setattr(coordinator_module, "read_request", lambda connection: request)
    replies = []
    def lost_send(data):
        replies.append(data)
        raise BrokenPipeError("injected lost ACK")
    coordinator.handle_connection(cast(socket.socket, SimpleNamespace(sendall=lost_send)))
    expected = ("prepare", operator.pid, "a") if action == "listener-prepare" else ("register", peer.pid, "a")
    assert coordinator.listener_registry.calls == [expected]
    assert not coordinator.listener_registry.closed
    assert replies == [b'{"ok":true,"accepted":true}\n']
    assert gate.status()["drained"] and not gate.status()["leased"]


def test_coordinator_close_drains_before_closing_listener_history(fleet):
    coordinator, gate, _, _, _, _ = fleet
    original = coordinator.listener_registry.close
    def close():
        assert gate.status()["drained"]
        original()
    coordinator.listener_registry.close = close
    coordinator.close()
    assert coordinator.listener_registry.closed


def test_known_preparation_residue_does_not_poison_other_roles(fleet):
    coordinator, gate, _, identities, peer, operator = fleet
    def prepare(*args):
        raise FleetBusy("known account residue")
    coordinator.listener_registry.prepare = prepare
    with pytest.raises(FleetBusy):
        coordinator.dispatch(operator, {"action": "listener-prepare", "role": "b"})
    assert coordinator.fatal is None and gate.status()["drained"]
    coordinator.dispatch(operator, {"action": "resume"})
    coordinator.dispatch(peer, {"action": "ci-pre-main"})
    assert identities["a"].admission_finished and gate.status()["leased"]


def test_startup_drains_and_singleton_cannot_be_duplicated(fleet):
    coordinator, gate, host, _, peer, operator = fleet
    assert gate.status()["drained"]
    assert host.calls == ["startup"]
    with pytest.raises(FleetUnavailable, match="coordinator"):
        FleetCoordinator(gate, [], host, authenticate=coordinator.authenticate,
                         owner_uid=os.getuid(), resource_guard=InjectedResourceGuard(),
                         host_activity_guard=InjectedHostActivityGuard(), default_daemon_guard=InjectedDefaultDaemonGuard())
    with pytest.raises(FleetBusy):
        coordinator.dispatch(peer, {"action": "ci-pre-main"})
    coordinator.dispatch(operator, {"action": "resume"})
    assert not gate.status()["drained"]


def test_default_broker_rejects_late_hook_before_authentication(fleet):
    coordinator, gate, host, identities, peer, operator = fleet
    coordinator.dispatch(operator, {"action": "resume"})
    before = list(host.calls)
    with pytest.raises(PermissionError, match="pre-main"):
        coordinator.dispatch(peer, {"action": "ci-start"})
    assert identities == {}
    assert host.calls == before
    assert not gate.status()["leased"]


def test_pre_main_request_requires_the_worker_itself(fleet):
    coordinator, gate, host, identities, peer, operator = fleet
    coordinator.dispatch(operator, {"action": "resume"})
    worker = Identity(peer.pid + 1)
    coordinator.authenticate = lambda *args, **kwargs: worker
    with pytest.raises(FleetUnavailable, match="Worker.*peer"):
        coordinator.dispatch(peer, {"action": "ci-pre-main"})
    assert worker.closed
    assert coordinator.jobs == {}
    assert gate.status()["drained"] and not gate.status()["leased"]
    assert not any(isinstance(call, tuple) and call[0] == "ci" for call in host.calls)


@pytest.mark.parametrize("value", [None, 0, 1, "true", "false", [], {}])
def test_pre_main_mode_requires_an_actual_boolean(tmp_path, value):
    root = tmp_path / "gate"
    FleetGate.initialize(root, owner_uid=os.getuid())
    with FleetGate(root, owner_uid=os.getuid()) as gate:
        initial = gate.status()
        with pytest.raises(FleetUnavailable, match="Boolean"):
            FleetCoordinator(gate, [], Readiness(), owner_uid=os.getuid(), require_pre_main=value)
        assert gate.status() == initial


def test_explicit_legacy_mode_is_distinct_from_default(tmp_path):
    root = tmp_path / "gate"
    FleetGate.initialize(root, owner_uid=os.getuid())
    role = SimpleNamespace(name="legacy", uid=2001)
    worker = Identity(123)
    with FleetGate(root, owner_uid=os.getuid()) as gate:
        coordinator = FleetCoordinator(gate, [role], Readiness(), owner_uid=os.getuid(),
            require_pre_main=False, authenticate=lambda *args, **kwargs: worker,
            listener_registry=InjectedListenerRegistry(), resource_guard=InjectedResourceGuard(),
            host_activity_guard=InjectedHostActivityGuard(), default_daemon_guard=InjectedDefaultDaemonGuard())
        try:
            coordinator.dispatch(Peer(os.getpid(), os.getuid(), os.getgid(), -1), {"action": "resume"})
            assert coordinator.dispatch(Peer(456, 2001, 2001, -1), {"action": "ci-start"}) == {"accepted": True}
            assert coordinator.jobs["legacy"].identity is worker
        finally:
            coordinator.close()


def test_privileged_owner_cannot_select_legacy_mode(monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(coordinator_module.os, "geteuid", lambda: 0)
        with pytest.raises(FleetUnavailable, match="privileged.*legacy"):
            # Deliberately partial double: rejection must precede gate use.
            gate = cast(FleetGate, SimpleNamespace(owner_uid=0))
            FleetCoordinator(gate, [], Readiness(), require_pre_main=False)


def test_two_ci_leases_are_shared_but_duplicate_role_is_denied(fleet):
    coordinator, gate, _, identities, peer, operator = fleet
    coordinator.dispatch(operator, {"action": "resume"})
    coordinator.dispatch(peer, {"action": "ci-pre-main"})
    coordinator.dispatch(Peer(124, 2002, 2002, -1), {"action": "ci-pre-main"})
    assert gate.status()["leased"]
    with pytest.raises(FleetBusy, match="role"):
        coordinator.dispatch(peer, {"action": "ci-pre-main"})
    assert not identities["a"].closed
    assert identities["a"].admission_finished
    assert identities["b"].admission_finished
    coordinator.dispatch(operator, {"action": "drain"})
    with pytest.raises(FleetBusy):
        coordinator.dispatch(operator, {"action": "work", "argv": ["true"]})


def test_admission_chain_handoff_occurs_after_readiness_before_acceptance(fleet):
    coordinator, gate, host, identities, peer, operator = fleet
    order = []

    def require(role, identity):
        for name in ("transition.lock", "work.lock"):
            with (gate.root / name).open("rb") as lock:
                with pytest.raises(BlockingIOError):
                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not identity.admission_finished
        order.append("provenance")

    coordinator.listener_registry.require = require

    def before(role, identity):
        assert not identity.admission_finished
        order.append("readiness")
        original = identity.finish_admission

        def finish():
            # Both real kernel locks must still be held during final handoff.
            for name in ("transition.lock", "work.lock"):
                with (gate.root / name).open("rb") as lock:
                    with pytest.raises(BlockingIOError):
                        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            order.append("finish")
            original()
        identity.finish_admission = finish

    host.before_ci = before
    coordinator.dispatch(operator, {"action": "resume"})
    coordinator.dispatch(peer, {"action": "ci-pre-main"})
    assert order == ["provenance", "readiness", "provenance", "finish"]
    assert identities["a"].admission_finished and gate.status()["leased"]


@pytest.mark.parametrize("missing", [False, True])
def test_failed_or_missing_admission_handoff_denies_and_drains(fleet, missing):
    coordinator, gate, host, identities, peer, operator = fleet

    def before(role, identity):
        def fail():
            raise FleetUnavailable("chain changed while readiness ran")
        identity.finish_admission = None if missing else fail

    host.before_ci = before
    coordinator.dispatch(operator, {"action": "resume"})
    with pytest.raises(FleetUnavailable):
        coordinator.dispatch(peer, {"action": "ci-pre-main"})
    assert not coordinator.jobs
    assert coordinator.fatal
    assert gate.status()["drained"] and not gate.status()["leased"]
    assert identities["a"].closed


def test_denied_readiness_does_not_finish_admission(fleet):
    coordinator, gate, host, identities, peer, operator = fleet

    def before(role, identity):
        raise FleetBusy("account residue")

    host.before_ci = before
    coordinator.dispatch(operator, {"action": "resume"})
    with pytest.raises(FleetBusy):
        coordinator.dispatch(peer, {"action": "ci-pre-main"})
    assert identities["a"].closed and not identities["a"].admission_finished
    assert not coordinator.jobs and not gate.status()["leased"]


@pytest.mark.parametrize("result", [False, True, "ok", 0])
def test_handoff_cannot_return_a_value_instead_of_its_required_success_contract(fleet, result):
    coordinator, gate, host, identities, peer, operator = fleet

    def before(role, identity):
        identity.finish_admission = lambda: result

    host.before_ci = before
    coordinator.dispatch(operator, {"action": "resume"})
    with pytest.raises(FleetUnavailable):
        coordinator.dispatch(peer, {"action": "ci-pre-main"})
    assert identities["a"].closed and coordinator.fatal and gate.status()["drained"]
    assert not gate.status()["leased"]


def test_busy_handoff_is_identity_failure_not_a_retriable_resource_wait(fleet):
    coordinator, gate, host, identities, peer, operator = fleet

    def before(role, identity):
        def fail():
            raise FleetBusy("unexpected identity handoff category")
        identity.finish_admission = fail

    host.before_ci = before
    coordinator.dispatch(operator, {"action": "resume"})
    with pytest.raises(FleetUnavailable):
        coordinator.dispatch(peer, {"action": "ci-pre-main"})
    assert identities["a"].closed and coordinator.fatal and gate.status()["drained"]
    assert not gate.status()["leased"]


@pytest.mark.parametrize("fault", [None, "orphan", "changed_ancestor", "close_failure"])
def test_real_gate_identity_and_account_reconciliation_composition(tmp_path, monkeypatch, fault):
    """Real gate/modules; service provenance, procfs and account census injected."""
    from dataclasses import replace
    from test_swan_fleet_identity import FakeProbe, ROLE, process
    from swan_fleet_identity import authenticate_peer
    import swan_fleet_account_census as account

    probe = FakeProbe()
    # A future protected-runtime adapter must supply this independently. Never
    # derive a persistent baseline from the census or arbitrary hook ancestors.
    persistent = (probe.processes[10],)
    context = (probe.boot, (4, 11), (4, 12))

    def census(uid):
        return account.AccountCensus(uid, context, tuple(account.TaskIdentity(
            item.pid, item.pid, item.starttime, item.starttime, item.ppid, "S",
            item.uids, item.gids, item.cgroup) for item in probe.processes.values()))

    monkeypatch.setattr(account, "census_account", census)
    host = Readiness()

    def before(role, identity):
        chain = identity.admission_processes()
        assert chain[-1:] == persistent
        account.require_account_baseline(role.uid, (*chain[:-1], *persistent),
                                         expected_context=context, probe=probe)
        if fault == "changed_ancestor":
            probe.processes[10] = replace(persistent[0], starttime=9000)
        elif fault == "close_failure":
            close = probe.close_pidfd

            def fail(fd):
                pid = probe.fds[fd]
                close(fd)
                if pid == 30:
                    raise OSError("close acknowledgement failed")
            probe.close_pidfd = fail

    def after(role, identity):
        account.require_account_baseline(role.uid, persistent, expected_context=context, probe=probe)

    host.before_ci, host.after_ci = before, after
    if fault == "orphan":
        probe.processes[99] = process(99, 1)
    root = tmp_path / "gate"
    FleetGate.initialize(root, owner_uid=os.getuid())
    with FleetGate(root, owner_uid=os.getuid()) as gate:
        # Historical late-hook handoff remains an explicit compatibility test,
        # not a production pre-main admission or whole-job exclusion claim.
        coordinator = FleetCoordinator(gate, [ROLE], host, owner_uid=os.getuid(), require_pre_main=False,
            listener_registry=InjectedListenerRegistry(), resource_guard=InjectedResourceGuard(),
            host_activity_guard=InjectedHostActivityGuard(), default_daemon_guard=InjectedDefaultDaemonGuard(),
            authenticate=lambda *args, **kwargs: authenticate_peer(*args, **kwargs, probe=probe))
        try:
            coordinator.dispatch(Peer(os.getpid(), os.getuid(), os.getgid(), -1), {"action": "resume"})
            peer = Peer(30, ROLE.uid, 4000, 7)
            if fault:
                with pytest.raises(FleetBusy if fault == "orphan" else FleetUnavailable):
                    coordinator.dispatch(peer, {"action": "ci-start"})
                assert not coordinator.jobs and not gate.status()["leased"]
                assert probe.fds == {7: 30}
                if fault != "orphan":
                    assert coordinator.fatal and gate.status()["drained"]
            else:
                assert coordinator.dispatch(peer, {"action": "ci-start"}) == {"accepted": True}
                assert sorted(probe.fds.values()) == [20, 30]
                probe.dead.add(30)
                probe.processes.pop(30)
                coordinator.poll()
                assert gate.status()["leased"]  # Normal hook exit is harmless.
                probe.dead.add(20)
                probe.processes.pop(20)
                probe.processes[99] = process(99, 1)
                coordinator.poll()
                assert gate.status()["leased"]  # Reparented residue retains protection.
                probe.processes.pop(99)
                coordinator.poll()
                assert not gate.status()["leased"] and not coordinator.jobs
                assert probe.fds == {7: 30}
        finally:
            coordinator.close()


def test_completion_is_advisory_and_residue_keeps_lease(fleet):
    coordinator, gate, host, identities, peer, operator = fleet
    coordinator.dispatch(operator, {"action": "resume"})
    coordinator.dispatch(peer, {"action": "ci-pre-main"})
    coordinator.dispatch(peer, {"action": "ci-completed"})
    coordinator.poll()
    assert gate.status()["leased"]
    identities["a"].alive = False
    host.residue = True
    coordinator.poll()
    assert gate.status()["leased"]
    host.residue = False
    coordinator.poll()
    assert not gate.status()["leased"]
    assert identities["a"].closed


@pytest.mark.parametrize("payload", [
    {"action": "drain"}, {"action": "resume"},
    {"action": "work", "argv": ["true"]},
    {"action": "ci-pre-main", "role": "b"},
    {"action": "ci-pre-main", "pid": 1},
])
def test_client_cannot_choose_identity_or_operator_actions(fleet, payload):
    coordinator, _, _, _, peer, _ = fleet
    with pytest.raises((PermissionError, ValueError)):
        coordinator.dispatch(peer, payload)


def test_unknown_uid_is_not_an_operator_or_runner(fleet):
    coordinator, _, _, _, _, _ = fleet
    with pytest.raises(PermissionError):
        coordinator.dispatch(Peer(123, 99999, 99999, -1), {"action": "status"})


def test_io_failure_is_sticky_and_cannot_be_resumed(fleet, monkeypatch):
    coordinator, gate, _, _, _, operator = fleet
    original = gate.begin_drain
    monkeypatch.setattr(gate, "begin_drain", lambda: (_ for _ in ()).throw(
        FleetUnavailable("storage failed")))
    with pytest.raises(FleetUnavailable):
        coordinator.dispatch(operator, {"action": "drain"})
    monkeypatch.setattr(gate, "begin_drain", original)
    with pytest.raises(FleetUnavailable, match="fatal"):
        coordinator.dispatch(operator, {"action": "resume"})


def test_work_is_exclusive_and_waits_for_descendants_not_client(fleet):
    coordinator, gate, host, _, _, operator = fleet
    coordinator.dispatch(operator, {"action": "work", "argv": ["true"]})
    assert gate.status() == {"drained": True, "leased": True}
    with pytest.raises(FleetBusy):
        coordinator.dispatch(operator, {"action": "resume"})
    host.work.alive = False
    host.residue = True
    coordinator.poll()
    assert gate.status()["leased"]
    host.residue = False
    coordinator.poll()
    assert not gate.status()["leased"]
    assert gate.status()["drained"]  # Work completion never auto-resumes CI.


def test_failed_work_launch_retains_reservation_until_restart(fleet):
    coordinator, gate, host, _, _, operator = fleet
    def failure(argv):
        raise FleetUnavailable("could have launched a scope")
    host.launch_work = failure
    with pytest.raises(FleetUnavailable):
        coordinator.dispatch(operator, {"action": "work", "argv": ["true"]})
    assert gate.status()["leased"]
    with pytest.raises(FleetUnavailable):
        coordinator.dispatch(operator, {"action": "resume"})


def test_real_socket_peer_has_kernel_pidfd_and_no_fd_leak():
    left, right = socket.socketpair()
    try:
        with socket_peer(left) as peer:
            assert (peer.pid, peer.uid, peer.gid) == (os.getpid(), os.getuid(), os.getgid())
            assert not os.get_inheritable(peer.pidfd)
            held = peer.pidfd
        with pytest.raises(OSError):
            os.fstat(held)
    finally:
        left.close()
        right.close()


@pytest.mark.parametrize("payload", [
    b'{"action":"status","action":"resume"}\n',
    b'[]\n', b'{}\nextra', b'x' * 4097, b'{"action":"status"}',
])
def test_protocol_rejects_ambiguous_or_unbounded_frames(payload):
    left, right = socket.socketpair()
    try:
        right.sendall(payload)
        right.shutdown(socket.SHUT_WR)
        with pytest.raises((ValueError, FleetUnavailable)):
            read_request(left)
    finally:
        left.close()
        right.close()


@pytest.mark.parametrize("action", [[], {}, None, True, 123])
def test_nonstring_action_is_rejected_without_crashing_transport(fleet, action):
    coordinator, _, _, _, peer, _ = fleet
    with pytest.raises(ValueError, match="action"):
        coordinator.dispatch(peer, {"action": action})


def test_unknown_lifetime_state_never_releases_lease(fleet):
    coordinator, gate, host, _, _, operator = fleet
    coordinator.dispatch(operator, {"action": "work", "argv": ["true"]})
    host.work.alive = None
    with pytest.raises(FleetUnavailable, match="lifetime"):
        coordinator.poll()
    assert gate.status()["leased"]


def test_real_exited_socket_peer_is_not_reinterpreted_as_a_reused_pid(tmp_path):
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    path = str(tmp_path / "socket")
    try:
        listener.bind(path)
        listener.listen(1)
        script = "import socket,sys; s=socket.socket(socket.AF_UNIX); s.connect(sys.argv[1])"
        subprocess.run([sys.executable, "-c", script, path], check=True, timeout=5)
        connection, _ = listener.accept()
        with connection, pytest.raises(FleetUnavailable):
            with socket_peer(connection):
                pytest.fail("dead connection peer authenticated")
    finally:
        listener.close()


def test_frame_deadline_is_absolute_not_extended_by_slow_bytes(monkeypatch):
    times = iter([0, 0.01, 0.02, 2.01])
    monkeypatch.setattr(coordinator_module.time, "monotonic", lambda: next(times))
    budgets = []
    connection = SimpleNamespace(settimeout=budgets.append, recv=lambda size: b" ")
    with pytest.raises(FleetUnavailable, match="deadline"):
        read_request(cast(socket.socket, connection))
    assert budgets == [1.99, 1.98]


def test_nested_protocol_payload_fails_as_a_bad_frame():
    left, right = socket.socketpair()
    try:
        right.sendall(b'{"action":' + b'[' * 1500 + b']' * 1500 + b'}\n')
        with pytest.raises(ValueError):
            read_request(left)
    finally:
        left.close()
        right.close()


@pytest.mark.parametrize("target", ["identity", "lease"])
def test_failed_handle_cleanup_fences_other_roles(fleet, monkeypatch, target):
    coordinator, gate, _, identities, peer, operator = fleet
    coordinator.dispatch(operator, {"action": "resume"})
    coordinator.dispatch(peer, {"action": "ci-pre-main"})
    identities["a"].alive = False
    handle = getattr(coordinator.jobs["a"], target)
    original = handle.close
    monkeypatch.setattr(handle, "close", lambda: (_ for _ in ()).throw(OSError("close failed")))
    try:
        with pytest.raises(FleetUnavailable, match="fatal"):
            coordinator.poll()
        assert gate.status()["drained"]
        with pytest.raises(FleetUnavailable):
            coordinator.dispatch(Peer(124, 2002, 2002, -1), {"action": "ci-pre-main"})
    finally:
        monkeypatch.setattr(handle, "close", original)


def test_real_operator_socket_status_and_bad_action_reply(fleet):
    coordinator, _, _, _, _, _ = fleet
    for payload, expected in ((b'{"action":"status"}\n', True),
                              (b'{"action":[]}\n', False)):
        left, right = socket.socketpair()
        try:
            worker = threading.Thread(target=coordinator.handle_connection, args=(left,))
            worker.start()
            right.sendall(payload)
            right.settimeout(3)
            response = json.loads(right.recv(4096))
            worker.join(timeout=3)
            assert not worker.is_alive()
            assert response["ok"] is expected
        finally:
            left.close()
            right.close()


def test_unsupported_socket_pidfd_has_no_pid_only_fallback():
    calls = []
    def unavailable(level, option):
        calls.append(option)
        raise OSError("unsupported socket pidfd")
    connection = SimpleNamespace(family=socket.AF_UNIX, getsockopt=unavailable)
    with pytest.raises(FleetUnavailable):
        with socket_peer(cast(socket.socket, connection)):
            pytest.fail("unsupported kernel admitted")
    assert calls == [77]
