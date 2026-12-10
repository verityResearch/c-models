"""Concrete assembly with real resources/leases; privileged observations are seams."""

from dataclasses import replace
import fcntl
import json
import os
from pathlib import Path
import socket
import sys
import threading
from types import SimpleNamespace
from typing import Any, cast

import pytest

import swan_fleet_assembly as assembly
import swan_fleet_coordinator as lifecycle
from swan_fleet_gate import FleetGate, FleetUnavailable
from test_swan_fleet_work import controller, fleet_resources, scope, InjectedManager  # noqa: F401
from test_swan_fleet_private_daemon import policy as private_policy
from test_swan_fleet_host_activity import POLICY as host_policy
from test_swan_fleet_labels import policy as label_policy, InjectedGitHub

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux concrete fleet assembly")


@pytest.fixture
def maintenance_ready(configured, monkeypatch):
    monkeypatch.setattr(assembly.service.ListenerRegistry, "require_stopped", lambda self, role: None,
        raising=False)
    original = assembly.work_module.WorkController._tool
    rows = {role.unit: {"Id": role.unit, "LoadState": "loaded", "ActiveState": "inactive",
        "SubState": "dead", "MainPID": "0", "ControlPID": "0", "Job": "", "NeedDaemonReload": "no"}
        for role in configured.policy.roles}
    def tool(subject, name, argv):
        if name == "ctl" and "show" in argv and argv[argv.index("show") + 1] in rows:
            row = rows[argv[argv.index("show") + 1]]
            return "".join(f"{key}={value}\n" for key, value in row.items()).encode()
        return original(subject, name, argv)
    monkeypatch.setattr(assembly.work_module.WorkController, "_tool", tool)
    configured.stop_rows = rows
    return configured


def test_maintenance_holds_real_kernel_locks_through_body(maintenance_ready, tmp_path):
    f = maintenance_ready
    with assembly.FleetAssembly(f.policy) as owner:
        owner.labels.withdraw()
        calls = list(f.github.calls)
        with FleetGate(Path(f.policy.state_root), owner_uid=os.getuid(), transition_timeout=0.02) as other:
            with owner.maintenance(not_after_utc=int(assembly.time.time()) + 300) as held:
                held.require()
                with pytest.raises(lifecycle.FleetBusy): other._lease(exclusive=False)
                with pytest.raises(FleetUnavailable, match="transition timeout"): other.resume(lambda: None)
                with pytest.raises(FleetUnavailable): lifecycle.CoordinatorOwnership(other)
                # Owned temporary update work occurs while the actual reservation is held.
                (tmp_path / "prepared-update").write_bytes(b"reviewed fixture bytes")
                held.require()
            with pytest.raises(FleetUnavailable): held.require()
            assert other.status() == {"drained": True, "leased": False}
        assert f.github.calls[:len(calls)] == calls
        assert all(call[0] == "GET" for call in f.github.calls[len(calls):])
        assert owner.coordinator.fatal is None


@pytest.mark.parametrize("fault", ["not_drained", "labels", "tracked_job", "tracked_work", "shared_lease",
    "exclusive_lease", "listener", "unit_active", "unit_job", "unit_control", "unit_reload", "unit_unknown"])
def test_maintenance_refuses_without_running_body_or_releasing_work(maintenance_ready, monkeypatch, fault):
    f = maintenance_ready
    with assembly.FleetAssembly(f.policy) as owner:
        if fault != "labels": owner.labels.withdraw()
        retained = None
        sentinel = cast(Any, object())  # Deliberately invalid retained-record denial input.
        if fault == "not_drained": owner.gate.resume(lambda: None)
        elif fault == "tracked_job": owner.coordinator.jobs["held"] = sentinel
        elif fault == "tracked_work": owner.coordinator.work = sentinel
        elif fault in {"shared_lease", "exclusive_lease"}: retained = owner.gate._lease(exclusive=fault == "exclusive_lease")
        elif fault == "listener":
            monkeypatch.setattr(owner.listeners, "require_stopped", lambda role: (_ for _ in ()).throw(lifecycle.FleetBusy("live")))
        elif fault.startswith("unit_"):
            row = next(iter(f.stop_rows.values()))
            key, value = {"unit_active": ("ActiveState", "active"), "unit_job": ("Job", "4/start"),
                "unit_control": ("ControlPID", "12"), "unit_reload": ("NeedDaemonReload", "yes"),
                "unit_unknown": ("LoadState", "not-found")}[fault]
            row[key] = value
        try:
            with pytest.raises((FleetUnavailable, lifecycle.FleetBusy)):
                with owner.maintenance(not_after_utc=int(assembly.time.time()) + 300):
                    pytest.fail("unready maintenance entered")
            if retained is not None:
                assert retained._descriptor is not None
                with pytest.raises(lifecycle.FleetBusy): owner.gate._lease(exclusive=True)
            if fault == "tracked_job": assert owner.coordinator.jobs["held"] is sentinel
            if fault == "tracked_work": assert owner.coordinator.work is sentinel
        finally:
            if retained is not None: retained.close()
            owner.coordinator.jobs.clear()
            owner.coordinator.work = None


@pytest.mark.parametrize("operation", ["dispatch", "poll", "close", "nested"])
def test_maintenance_refuses_reentrant_lifecycle_apis(maintenance_ready, operation):
    with assembly.FleetAssembly(maintenance_ready.policy) as owner:
        owner.labels.withdraw()
        with owner.maintenance(not_after_utc=int(assembly.time.time()) + 300) as held:
            with pytest.raises(lifecycle.FleetBusy):
                if operation == "dispatch": owner.dispatch(lifecycle.Peer(1, os.getuid(), os.getgid(), -1), {"action": "status"})
                elif operation == "poll": owner.poll()
                elif operation == "close": owner.close()
                else:
                    with owner.maintenance(not_after_utc=int(assembly.time.time()) + 300): pytest.fail("nested")
            held.require()
        assert owner.coordinator.fatal is None


@pytest.mark.parametrize("fault", ["body", "expiry", "monotonic", "binding", "late_activity"])
def test_maintenance_late_failure_preserves_output_and_denial(maintenance_ready, tmp_path, monkeypatch, fault):
    with assembly.FleetAssembly(maintenance_ready.policy) as owner:
        owner.labels.withdraw()
        output = tmp_path / "partial-update"
        with pytest.raises((ValueError, FleetUnavailable, lifecycle.FleetBusy)):
            with owner.maintenance(not_after_utc=int(assembly.time.time()) + 300):
                output.write_bytes(b"preserve partial output")
                if fault == "body": raise ValueError("update interrupted")
                elif fault == "expiry": monkeypatch.setattr(assembly.time, "time", lambda: 10**20)
                elif fault == "monotonic": monkeypatch.setattr(assembly.time, "monotonic", lambda: 10**20)
                elif fault == "binding": monkeypatch.setattr(owner.coordinator, "readiness", object())
                else: next(iter(maintenance_ready.stop_rows.values()))["MainPID"] = "123"
        assert output.read_bytes() == b"preserve partial output"
        assert owner.coordinator.fatal and owner.gate.status()["drained"]


@pytest.mark.parametrize("value", [None, True, 0, -1, 1.5, float("nan"), "123", 10**20])
def test_maintenance_requires_explicit_bounded_integer_expiry(maintenance_ready, value):
    with assembly.FleetAssembly(maintenance_ready.policy) as owner:
        owner.labels.withdraw()
        with pytest.raises(FleetUnavailable):
            with owner.maintenance(not_after_utc=value): pytest.fail("invalid expiry")


@pytest.mark.parametrize("fault", ["unlocked", "shared", "inheritable", "closed"])
def test_maintenance_rejects_lost_original_exclusive_descriptor(maintenance_ready, fault):
    with assembly.FleetAssembly(maintenance_ready.policy) as owner:
        owner.labels.withdraw()
        with pytest.raises(FleetUnavailable):
            with owner.maintenance(not_after_utc=int(assembly.time.time()) + 300) as held:
                if fault == "unlocked": fcntl.flock(held._fd, fcntl.LOCK_UN)
                elif fault == "shared": fcntl.flock(held._fd, fcntl.LOCK_SH)
                elif fault == "inheritable": os.set_inheritable(held._fd, True)
                else: held._lease.close()
                held.require()
        assert held._closed and held._lease._descriptor is None
        assert owner.coordinator.fatal and owner.gate.status() == {"drained": True, "leased": False}


def test_maintenance_cannot_be_borrowed_by_another_thread(maintenance_ready):
    with assembly.FleetAssembly(maintenance_ready.policy) as owner:
        owner.labels.withdraw()
        with owner.maintenance(not_after_utc=int(assembly.time.time()) + 300) as held:
            errors = []
            def borrow():
                try: held.require()
                except FleetUnavailable as exc: errors.append(exc)
            thread = threading.Thread(target=borrow)
            thread.start()
            thread.join(timeout=5)
            assert not thread.is_alive() and len(errors) == 1
            held.require()
        assert owner.coordinator.fatal is None


@pytest.mark.parametrize("clock", ["time", "monotonic"])
@pytest.mark.parametrize("fault", ["rollback", "nan", "infinity", "bool"])
def test_maintenance_clock_failure_denies_completion(maintenance_ready, monkeypatch, clock, fault):
    with assembly.FleetAssembly(maintenance_ready.policy) as owner:
        owner.labels.withdraw()
        with pytest.raises(FleetUnavailable):
            with owner.maintenance(not_after_utc=int(assembly.time.time()) + 300):
                value = {"rollback": 0, "nan": float("nan"), "infinity": float("inf"), "bool": True}[fault]
                monkeypatch.setattr(assembly.time, clock, lambda: value)
        assert owner.coordinator.fatal and owner.gate.status()["drained"]


@pytest.mark.parametrize("fault", ["duplicate", "missing", "extra", "identity", "encoding", "large",
    "no_newline", "pid_negative", "pid_leading_zero", "pid_large", "job", "reload", "active", "substate"])
def test_maintenance_service_reply_is_exact_and_fail_closed(fault):
    unit = "fixture.service"
    row = {"Id": unit, "LoadState": "loaded", "ActiveState": "inactive", "SubState": "dead",
        "MainPID": "0", "ControlPID": "0", "Job": "", "NeedDaemonReload": "no"}
    if fault == "missing": del row["Job"]
    elif fault == "extra": row["Other"] = ""
    elif fault == "identity": row["Id"] = "other.service"
    elif fault.startswith("pid_"):
        row["MainPID"] = {"pid_negative": "-1", "pid_leading_zero": "00", "pid_large": "1" * 11}[fault]
    elif fault in {"job", "reload", "active", "substate"}:
        key, value = {"job": ("Job", "1"), "reload": ("NeedDaemonReload", "unknown"),
            "active": ("ActiveState", "reloading"), "substate": ("SubState", "running")}[fault]
        row[key] = value
    raw = "".join(f"{key}={value}\n" for key, value in row.items()).encode()
    if fault == "duplicate": raw += b"MainPID=0\n"
    elif fault == "encoding": raw += b"\xff\n"
    elif fault == "large": raw += b"x" * 8192 + b"\n"
    elif fault == "no_newline": raw = raw[:-1]
    with pytest.raises((FleetUnavailable, lifecycle.FleetBusy)): assembly._stopped_unit(raw, unit)


@pytest.fixture
def configured(controller, tmp_path, monkeypatch):
    work, _ = controller
    context, namespace = work.policy.host_context, work.policy.cgroup_namespace
    profiles = []
    for role in work.roles:
        base = private_policy()
        root = f"/run/cm-{role.name}"
        group = str(Path(role.cgroup).parent)
        docker = replace(base.docker, socket=root + "/docker.sock", socket_gid=role.uid,
            unit=f"docker-{role.name}.service", cgroup=group + f"/docker-{role.name}.service",
            boot_id=context[0], engine_id=f"reviewed-{role.name}", data_root=f"/var/lib/cm-{role.name}/data")
        profiles.append((role.name, replace(base, docker=docker, host_context=context,
            cgroup_namespace=namespace, config=f"/etc/cm-{role.name}/daemon.json",
            exec_root=root + "/exec", pidfile=root + "/docker.pid", cgroup_parent=group)))
    default = assembly.default_daemon.DirectDefaultPolicy(replace(private_policy().docker,
        socket="/run/default-docker.sock", unit="docker.service", cgroup="/system.slice/docker.service",
        boot_id=context[0], engine_id="default-engine", data_root="/var/lib/default-docker"), context, namespace)
    p = assembly.AssemblyPolicy(str(tmp_path / "state"), work.roles,
        tuple((r.name, assembly.launch.FilePin(f"/etc/fleet/{r.name}.json", "d" * 64)) for r in work.roles),
        tuple(profiles), work.resources.policy, work.policy,
        replace(host_policy, host_context=context, cgroup_namespace=namespace,
            busctl_sha256=work.policy.busctl_sha256), default, label_policy(),
        "/root/fleet-credentials", "a" * 64)
    FleetGate.initialize(Path(p.state_root), owner_uid=os.getuid())
    # Root identity is injected. Constructors, object types, FDs and kernel locks are real.
    monkeypatch.setattr(assembly, "ROOT_UID", os.getuid())
    monkeypatch.setattr(assembly, "_root", lambda: None)
    monkeypatch.setattr(assembly.service.ListenerRegistry, "require_idle", lambda self, role: None)
    monkeypatch.setattr(assembly.activity.HostActivityGuard, "require_idle", lambda self: None)
    monkeypatch.setattr(assembly.default_daemon.DefaultDaemonGuard, "require_idle", lambda self, registry, roles: None)
    managers = {}
    def tool(subject, name, argv):
        if id(subject) not in managers: managers[id(subject)] = InjectedManager(subject)
        return managers[id(subject)].tool(name, argv)
    monkeypatch.setattr(assembly.work_module.WorkController, "_tool", tool)
    github = InjectedGitHub(p.labels)
    monkeypatch.setattr(assembly.GhLabelAPI, "request", lambda self, *args: github.request(*args))
    return SimpleNamespace(policy=p, managers=managers, github=github)


def test_actual_assembly_shares_every_original_guard_and_starts_drained(configured):
    with assembly.FleetAssembly(configured.policy) as owner:
        c = owner.coordinator
        assert type(c) is lifecycle.FleetCoordinator and c.require_pre_main
        assert c.resource_guard is owner.resources is owner.work.resources
        assert owner.work.roles is configured.policy.roles
        assert c.readiness is owner.readiness and owner.readiness.work is owner.work
        assert owner.readiness.labels is owner.labels and owner.labels.gate is owner.gate is c.gate
        assert c.listener_registry is owner.listeners and c.default_daemon_guard is owner.default
        assert c.host_activity_guard is owner.host and owner.labels.api is owner.api
        assert owner.gate.status() == {"drained": True, "leased": False}
        assert not configured.github.calls
    assert owner.work.closed and owner.resources._closed and owner.listeners._closed
    assert owner.coordinator._closed and owner.gate._directory is None


@pytest.mark.parametrize("field", ["roles", "listener_pins", "private_daemons"])
def test_missing_or_duplicate_roles_are_rejected_before_opening_gate(configured, monkeypatch, field):
    original = getattr(configured.policy, field)
    monkeypatch.setattr(assembly, "FleetGate", lambda *a, **k: pytest.fail("invalid policy touched gate"))
    for values in ((), original[:1], (*original, original[0])):
        with pytest.raises(FleetUnavailable): assembly.FleetAssembly(replace(configured.policy, **{field: values}))


@pytest.mark.parametrize("field", ["foreign", "default", "work"])
def test_cross_component_host_context_must_match(configured, field):
    p = configured.policy
    value = getattr(p, field)
    changed = replace(value, host_context=(value.host_context[0], value.host_context[1], (9, 999)))
    with pytest.raises(FleetUnavailable): assembly.FleetAssembly(replace(p, **{field: changed}))


def test_competing_assembly_never_drains_or_closes_existing_owner(configured):
    with assembly.FleetAssembly(configured.policy) as first:
        first.gate.resume(lambda: None)
        with pytest.raises(FleetUnavailable): assembly.FleetAssembly(configured.policy)
        assert first.gate.status() == {"drained": False, "leased": False}
        assert first.dispatch(lifecycle.Peer(os.getpid(), os.getuid(), os.getgid(), -1), {"action": "status"})["drained"] is False


@pytest.mark.parametrize("field", ["resources", "work", "listeners", "host", "default", "readiness", "labels", "api"])
def test_replaced_component_drains_original_without_using_replacement(configured, field):
    with assembly.FleetAssembly(configured.policy) as owner:
        original = getattr(owner, field)
        owner.gate.resume(lambda: None)
        setattr(owner, field, object())
        with pytest.raises(FleetUnavailable): owner.poll()
        assert owner.coordinator.fatal and owner.gate.status()["drained"]
        setattr(owner, field, original)


def test_work_survives_assembly_close_without_stop_or_label_mutation(configured):
    owner = assembly.FleetAssembly(configured.policy)
    peer = lifecycle.Peer(os.getpid(), os.getuid(), os.getgid(), -1)
    owner.dispatch(peer, {"action": "drain"})
    owner.dispatch(peer, {"action": "work", "argv": ["/usr/bin/true"]})
    manager = configured.managers[id(owner.work)]
    calls = len(configured.github.calls)
    assert owner.gate.status()["leased"] and not manager.stops()
    owner.close()
    owner.close()
    assert not manager.stops() and len(configured.github.calls) == calls
    with FleetGate(Path(configured.policy.state_root), owner_uid=os.getuid()) as gate:
        assert gate.status()["drained"]


def test_singleton_transfer_rejects_wrong_gate_without_closing_original(configured):
    first = FleetGate(Path(configured.policy.state_root), owner_uid=os.getuid())
    second = FleetGate(Path(configured.policy.state_root), owner_uid=os.getuid())
    try:
        with lifecycle.CoordinatorOwnership(first) as token:
            with pytest.raises(FleetUnavailable): token.claim(second)
            with pytest.raises(FleetUnavailable): lifecycle.CoordinatorOwnership(second)
            token.claim(first)
            with pytest.raises(FleetUnavailable): token.claim(first)
            with pytest.raises(FleetUnavailable): lifecycle.CoordinatorOwnership(second)
    finally:
        first.close()
        second.close()


def test_lost_original_singleton_denies_before_poll_or_reply(configured):
    with assembly.FleetAssembly(configured.policy) as owner:
        owner.gate.resume(lambda: None)
        owner.ownership._socket.close()
        with pytest.raises(FleetUnavailable): owner.poll()
        assert owner.coordinator.fatal and owner.gate.status()["drained"]


@pytest.mark.parametrize("fault", ["pid", "namespace", "inheritable"])
def test_changed_singleton_context_denies_during_use(configured, monkeypatch, fault):
    with assembly.FleetAssembly(configured.policy) as owner:
        owner.gate.resume(lambda: None)
        if fault == "pid": owner.ownership._pid += 1
        elif fault == "namespace": owner.ownership._namespace = (9, 999)
        else: owner.ownership._socket.set_inheritable(True)
        with pytest.raises(FleetUnavailable): owner.poll()
        assert owner.coordinator.fatal and owner.gate.status()["drained"]


@pytest.mark.parametrize("point", ["registry", "resources", "work", "foreign", "default", "api", "startup"])
def test_partial_construction_unwinds_handles_and_retains_drain(configured, monkeypatch, point):
    def fail(*args, **kwargs): raise FleetUnavailable("injected construction failure")
    classes = {"registry":assembly.service.ListenerRegistry, "resources":assembly.resources.FleetResourceGuard,
        "work":assembly.work_module.WorkController, "foreign":assembly.activity.HostActivityGuard,
        "default":assembly.default_daemon.DefaultDaemonGuard, "api":assembly.GhLabelAPI}
    if point == "startup": monkeypatch.setattr(assembly.work_module.WorkReadiness, "startup", fail)
    else: monkeypatch.setattr(classes[point], "__init__", fail)
    with FleetGate(Path(configured.policy.state_root), owner_uid=os.getuid()) as gate:
        gate.resume(lambda: None)
    before = len(os.listdir("/proc/thread-self/fd"))
    with pytest.raises(FleetUnavailable): assembly.FleetAssembly(configured.policy)
    assert len(os.listdir("/proc/thread-self/fd")) == before
    with FleetGate(Path(configured.policy.state_root), owner_uid=os.getuid()) as gate:
        assert gate.status()["drained"]
        with lifecycle.CoordinatorOwnership(gate): pass  # Original partial singleton released.


def test_close_failure_does_not_skip_remaining_original_dependencies(configured, monkeypatch):
    closed = []
    with monkeypatch.context() as patch:
        for cls, name in [(lifecycle.FleetCoordinator,"coordinator"),
                (assembly.work_module.WorkController,"work"), (assembly.resources.FleetResourceGuard,"resources"),
                (assembly.service.ListenerRegistry,"registry"), (assembly.FleetGate,"gate")]:
            original = cls.close
            def close(subject, original=original, name=name):
                closed.append(name)
                original(subject)
                if name == "work": raise FleetUnavailable("injected close acknowledgement failure")
            patch.setattr(cls, "close", close)
        owner = assembly.FleetAssembly(configured.policy)
        with pytest.raises(FleetUnavailable): owner.close()
        assert closed.index("coordinator") < closed.index("work") < closed.index("resources") < closed.index("gate")
        assert owner.work.closed and owner.resources._closed and owner.listeners._closed
        assert owner.ownership._closed and owner.gate._directory is None
    owner.close()


def test_native_unprivileged_assembly_cannot_open_any_gate(monkeypatch):
    if os.getuid() == 0: pytest.skip("native ordinary-user root refusal")
    monkeypatch.setattr(assembly, "FleetGate", lambda *a, **k: pytest.fail("native non-root opened state"))
    with pytest.raises(FleetUnavailable): assembly.FleetAssembly(cast(Any, None))


@pytest.mark.parametrize("changed", [False, True])
def test_real_protocol_checks_graph_before_ack_and_retains_work(configured, changed):
    with assembly.FleetAssembly(configured.policy) as owner:
        operator = lifecycle.Peer(os.getpid(), os.getuid(), os.getgid(), -1)
        owner.dispatch(operator, {"action": "drain"})
        original = owner.coordinator.dispatch
        host = owner.host
        def dispatch(peer, request):
            result = original(peer, request)
            if changed: owner.host = cast(Any, object())
            return result
        owner.coordinator.dispatch = dispatch
        client, server = socket.socketpair()
        client.settimeout(5)
        errors = []
        def serve():
            try:
                with server: owner.handle_connection(server)
            except FleetUnavailable as exc: errors.append(exc)
        thread = threading.Thread(target=serve)
        thread.start()
        try:
            client.sendall(b'{"action":"work","argv":["/usr/bin/true"]}\n')
            reply = json.loads(client.recv(4096))
        finally:
            client.close()
            thread.join(timeout=6)
            owner.host = host
        assert not thread.is_alive()
        assert reply == ({"ok": False, "error": "FleetUnavailable"} if changed else {"ok": True, "accepted": True})
        assert bool(errors) is changed
        assert owner.gate.status() == {"drained": True, "leased": True}
        assert not configured.managers[id(owner.work)].stops()


@pytest.mark.parametrize("other_gate", [False, True])
def test_rejected_coordinator_transfer_never_closes_existing_token(configured, other_gate):
    with assembly.FleetAssembly(configured.policy) as owner:
        owner.gate.resume(lambda: None)
        gate = FleetGate(Path(configured.policy.state_root), owner_uid=os.getuid()) if other_gate else owner.gate
        try:
            with pytest.raises(FleetUnavailable):
                lifecycle.FleetCoordinator(gate, configured.policy.roles, owner.readiness,
                    owner_uid=os.getuid(), listener_registry=owner.listeners,
                    resource_guard=owner.resources, host_activity_guard=owner.host,
                    default_daemon_guard=owner.default, ownership=owner.ownership)
            owner.ownership.require(owner.gate)
            assert owner.gate.status() == {"drained": False, "leased": False}
            with pytest.raises(FleetUnavailable): lifecycle.CoordinatorOwnership(gate)
        finally:
            if other_gate: gate.close()


@pytest.mark.parametrize("broker_timeout", [15.0, 90.0])
def test_expired_work_reply_cannot_acknowledge_but_retains_work(configured, monkeypatch, broker_timeout):
    monkeypatch.setattr(assembly.launch, "BROKER_TIMEOUT", broker_timeout)
    with assembly.FleetAssembly(configured.policy) as owner:
        operator = lifecycle.Peer(os.getpid(), os.getuid(), os.getgid(), -1)
        owner.dispatch(operator, {"action": "drain"})
        clock = SimpleNamespace(now=10.0)
        monkeypatch.setattr(lifecycle.time, "monotonic", lambda: clock.now)
        original = owner.coordinator.dispatch
        def delayed(peer, request):
            result = original(peer, request)
            clock.now += broker_timeout + 1.0
            return result
        owner.coordinator.dispatch = delayed
        client, server = socket.socketpair()
        client.settimeout(5)
        errors = []
        def serve():
            try:
                with server: owner.handle_connection(server)
            except FleetUnavailable as exc: errors.append(exc)
        thread = threading.Thread(target=serve)
        thread.start()
        try:
            client.sendall(b'{"action":"work","argv":["/usr/bin/true"]}\n')
            received = client.recv(4096)
        finally:
            client.close()
            thread.join(timeout=6)
        assert not thread.is_alive()
        assert received == b"" and errors and owner.coordinator.fatal
        assert owner.gate.status() == {"drained": True, "leased": True}
        assert not configured.managers[id(owner.work)].stops()


def test_oversized_status_never_sends_an_unbounded_reply(configured):
    with assembly.FleetAssembly(configured.policy) as owner:
        owner.coordinator.fatal = "sensitive-detail" * 1000
        client, server = socket.socketpair()
        client.settimeout(5)
        errors = []
        def serve():
            try:
                with server: owner.handle_connection(server)
            except FleetUnavailable as exc: errors.append(exc)
        thread = threading.Thread(target=serve)
        thread.start()
        try:
            client.sendall(b'{"action":"status"}\n')
            raw = bytearray()
            while block := client.recv(65536): raw.extend(block)
        finally:
            client.close()
            thread.join(timeout=6)
        assert not thread.is_alive() and errors
        assert len(raw) <= lifecycle.MAX_FRAME and b"sensitive-detail" not in raw
        assert json.loads(raw) == {"ok": False, "error": "FleetUnavailable"}


def test_unexpected_os_permission_error_is_still_fatal(configured):
    with assembly.FleetAssembly(configured.policy) as owner:
        def unreadable(): raise PermissionError("protected input inaccessible")
        with pytest.raises(FleetUnavailable): owner._invoke(unreadable)
        assert owner.coordinator.fatal and owner.gate.status()["drained"]


def test_maintenance_budget_covers_measured_entry_and_exit(maintenance_ready, monkeypatch):
    """Two observed58s boundaries fit a bounded offline maintenance window."""
    with assembly.FleetAssembly(maintenance_ready.policy) as owner:
        owner.labels.withdraw()
        wall, mono = assembly._clock()
        elapsed, observations = [0.0], []
        original = owner._maintenance_ready
        def readiness():
            original()
            elapsed[0] += 58.0
            observations.append(elapsed[0])
        monkeypatch.setattr(assembly, "_clock", lambda: (wall + elapsed[0], mono + elapsed[0]))
        monkeypatch.setattr(owner, "_maintenance_ready", readiness)
        with owner.maintenance(not_after_utc=int(wall) + 300) as held:
            assert observations == [58.0]
        assert held._deadline == mono + 180
        assert observations == [58.0, 116.0]
        assert held._closed and owner.coordinator.fatal is None


@pytest.mark.parametrize("caller_seconds", [100, 300])
def test_maintenance_fixed_or_earlier_caller_expiry_preserves_partial_output(
        maintenance_ready, monkeypatch, tmp_path, caller_seconds):
    with assembly.FleetAssembly(maintenance_ready.policy) as owner:
        owner.labels.withdraw()
        wall, mono = assembly._clock()
        elapsed = [0.0]
        monkeypatch.setattr(assembly, "_clock", lambda: (wall + elapsed[0], mono + elapsed[0]))
        cutoff = int(wall) + caller_seconds
        output = tmp_path / "partial-update"
        with pytest.raises(FleetUnavailable, match="expired"):
            with owner.maintenance(not_after_utc=cutoff) as held:
                assert held._deadline == min(mono + 180, mono + cutoff - wall)
                output.write_bytes(b"retained update evidence")
                elapsed[0] = held._deadline - mono
        assert output.read_bytes() == b"retained update evidence"
        assert held._closed and owner.coordinator.fatal
        assert owner.gate.status() == {"drained": True, "leased": False}
