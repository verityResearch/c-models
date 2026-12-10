#!/usr/bin/env python3
"""Own concrete fleet guards and startup/shutdown ordering; no installed broker.

The protected caller must supply a reviewed typed policy. No policy loader,
listener loop, configuration discovery, source installer or native trial exists
here. Use this owner's dispatch/connection/poll methods, not raw coordinator calls.
"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path, PurePosixPath
import socket
import re
import sys
import threading
import time
from typing import Any, Callable, Iterator

import swan_fleet_coordinator as lifecycle
from swan_fleet_gate import FleetBusy, FleetGate, FleetUnavailable, Lease
import swan_fleet_identity as identity
import swan_fleet_launch as launch
import swan_fleet_service as service
import swan_fleet_private_daemon as private
import swan_fleet_resources as resources
import swan_fleet_host_activity as activity
import swan_fleet_default_daemon as default_daemon
import swan_fleet_work as work_module
import swan_fleet_labels as labels_module
from swan_fleet_label_api import GhLabelAPI
import swan_fleet_policy as protected

ROOT_UID = 0
# D-20260913-05: both complete native boundary checks consume about116s.
MAINTENANCE_SECONDS = 180.0
_STOP_FIELDS = {"Id", "LoadState", "ActiveState", "SubState", "MainPID", "ControlPID", "Job", "NeedDaemonReload"}


def _clock() -> tuple[float, float]:
    wall, mono = time.time(), time.monotonic()
    if any(type(value) not in {int, float} or not math.isfinite(value) or value < 0 for value in (wall, mono)):
        raise FleetUnavailable("maintenance clock unavailable")
    return wall, mono


def _stopped_unit(raw: bytes, unit: str) -> None:
    try:
        if type(raw) is not bytes or len(raw) > 8192 or not raw.endswith(b"\n"):
            raise ValueError("unit reply bounds")
        rows = {}
        for line in raw.decode("ascii").splitlines():
            key, sep, value = line.partition("=")
            if not sep or key not in _STOP_FIELDS or key in rows: raise ValueError("unit reply fields")
            rows[key] = value
        if set(rows) != _STOP_FIELDS or rows["Id"] != unit or rows["LoadState"] != "loaded":
            raise ValueError("unit identity/load state")
        if any(re.fullmatch(r"0|[1-9][0-9]{0,9}", rows[key]) is None for key in ("MainPID", "ControlPID")):
            raise ValueError("unit process identity")
        if any(rows[key] != value for key, value in {"ActiveState": "inactive", "SubState": "dead",
                "MainPID": "0", "ControlPID": "0", "Job": "", "NeedDaemonReload": "no"}.items()):
            raise FleetBusy("compute service is not stopped and transition-free")
    except (ValueError, UnicodeError) as exc:
        raise FleetUnavailable("maintenance service observation unavailable") from exc


class MaintenanceWindow:
    """Borrowed same-process exclusion, not update-file or deployment authority."""

    def __init__(self, owner: FleetAssembly, lease: Lease, not_after: int,
                 clocks: tuple[float, float]):
        if lease._descriptor is None: raise FleetUnavailable("maintenance lease is closed")
        self._owner, self._lease, self._fd = owner, lease, lease._descriptor
        self._pid, self._thread = os.getpid(), threading.get_ident()
        self._wall, self._mono = clocks
        self._not_after, self._deadline = not_after, min(self._mono + MAINTENANCE_SECONDS, self._mono + not_after - self._wall)
        info = os.fstat(self._fd)
        self._inode = (info.st_dev, info.st_ino)
        self._closed = False

    def _custody(self) -> None:
        wall, mono = _clock()
        if (self._closed or self._owner._maintenance is not self or os.getpid() != self._pid
                or threading.get_ident() != self._thread or self._lease._descriptor != self._fd
                or wall < self._wall or wall >= self._not_after or mono < self._mono or mono >= self._deadline):
            raise FleetUnavailable("maintenance window expired or custody changed")
        self._wall, self._mono = wall, mono
        try:
            info = os.fstat(self._fd)
            if (info.st_dev, info.st_ino) != self._inode or os.get_inheritable(self._fd):
                raise ValueError("maintenance descriptor changed")
            with open(f"/proc/thread-self/fdinfo/{self._fd}", encoding="ascii") as stream:
                raw = stream.read(4097)
            locks = [line for line in raw.splitlines() if line.startswith("lock:")]
            match = None if len(locks) != 1 else re.fullmatch(
                r"lock:\s+[1-9][0-9]*:\s+FLOCK\s+ADVISORY\s+WRITE\s+([1-9][0-9]*)\s+"
                r"([0-9a-f]+):([0-9a-f]+):([0-9]+)\s+0\s+EOF", locks[0])
            if (len(raw) > 4096 or match is None or tuple(int(match[n], 16 if n in (2, 3) else 10)
                    for n in (1, 2, 3, 4)) != (self._pid, os.major(info.st_dev), os.minor(info.st_dev), info.st_ino)):
                raise ValueError("original exclusive maintenance lock is unavailable")
        except (OSError, ValueError) as exc:
            raise FleetUnavailable("maintenance kernel lease observation unavailable") from exc
        self._owner._check()
        self._owner.gate._check_seal()
        if not self._owner.gate._drained(): raise FleetUnavailable("maintenance drain disappeared")

    def require(self) -> None:
        """Recheck the original kernel lease, complete readiness and expiry."""
        self._custody()
        self._owner._maintenance_ready()
        self._custody()


@dataclass(frozen=True)
class AssemblyPolicy:
    """Complete caller-reviewed inputs, never current-state enrollment."""

    state_root: str
    roles: tuple[identity.RoleIdentity, ...]
    listener_pins: tuple[tuple[str, launch.FilePin], ...]
    private_daemons: tuple[tuple[str, private.PrivatePolicy], ...]
    resources: resources.ResourcePolicy
    work: work_module.WorkPolicy
    foreign: activity.HostActivityPolicy
    default: default_daemon.DefaultPolicy
    labels: labels_module.LabelPolicy
    operator_config: str
    gh_sha256: str


def _root() -> None:
    if (sys.platform != "linux" or os.getresuid() != (0, 0, 0) or os.getresgid() != (0, 0, 0)
            or lifecycle.CoordinatorOwnership._netns() != (
                os.stat("/proc/1/ns/net").st_dev, os.stat("/proc/1/ns/net").st_ino)):
        raise FleetUnavailable("assembly requires root in the host network namespace")


def _maps(p: AssemblyPolicy) -> tuple[dict[str, launch.FilePin], dict[str, private.PrivatePolicy]]:
    if (type(p) is not AssemblyPolicy or type(p.roles) is not tuple or not 1 <= len(p.roles) <= 16
            or any(type(r) is not identity.RoleIdentity for r in p.roles)
            or type(p.listener_pins) is not tuple or type(p.private_daemons) is not tuple
            or any(type(row) is not tuple or len(row) != 2 or type(row[0]) is not str
                   for row in (*p.listener_pins, *p.private_daemons))):
        raise FleetUnavailable("complete typed assembly policy required")
    for role in p.roles:
        identity._validate_role(role)
    names = {r.name for r in p.roles}
    pins, daemons = dict(p.listener_pins), dict(p.private_daemons)
    if (len(names) != len(p.roles) or len({r.uid for r in p.roles}) != len(p.roles)
            or len({r.unit for r in p.roles}) != len(p.roles)
            or len(pins) != len(p.listener_pins) or len(daemons) != len(p.private_daemons)
            or set(pins) != names or set(daemons) != names
            or any(type(pin) is not launch.FilePin for pin in pins.values())):
        raise FleetUnavailable("assembly role maps differ or contain duplicate identities")
    for pin in pins.values():
        launch._pin({"path": pin.path, "sha256": pin.sha256})
    protected._canonical(p.state_root, absolute=True)
    protected._canonical(p.operator_config, absolute=True)
    if not protected._sha(p.gh_sha256):
        raise FleetUnavailable("operator binary pin required")
    resources._policy(p.resources)
    work_module._policy(p.work)
    activity._policy(p.foreign)
    default_daemon._policy(p.default)
    labels_module.validate_policy(p.labels)
    service._daemon_map(daemons, names)
    if (names != {b.name for b in p.resources.roles}
            or names != {r.role for r in p.labels.runners if r.kind != "control"}
            or p.resources.context != (*p.work.host_context[:2], p.work.cgroup_namespace)
            or any(profile.host_context != p.work.host_context or profile.cgroup_namespace != p.work.cgroup_namespace
                   for profile in (p.foreign, p.default, *daemons.values()))
            or p.foreign.busctl_sha256 != p.work.busctl_sha256
            or p.work.uid in {r.uid for r in p.roles}
            or p.work.gid in {d.docker.socket_gid for d in daemons.values()}
            or service._overlap(p.state_root, p.operator_config)):
        raise FleetUnavailable("assembly contexts, coverage or account boundaries differ")
    budgets = {b.name: b for b in p.resources.roles}
    for role in p.roles:
        if (not PurePosixPath(role.cgroup).is_relative_to(budgets[role.name].cgroup)
                or role.cgroup == budgets[role.name].cgroup
                or str(PurePosixPath(role.cgroup).parent) != daemons[role.name].cgroup_parent):
            raise FleetUnavailable("assembly role scope differs from its daemon/resource boundary")
    return pins, daemons


class FleetAssembly:
    """Construct and retain one actual coordinator graph; never own workload exit."""

    def __init__(self, policy: AssemblyPolicy):
        self._stack = ExitStack()
        self._closed = False
        self._maintenance: MaintenanceWindow | None = None
        try:
            _root()
            pins, daemons = _maps(policy)
            self.policy = policy
            self.gate = FleetGate(Path(policy.state_root), owner_uid=ROOT_UID)
            self._stack.callback(self.gate.close)
            self.ownership = lifecycle.CoordinatorOwnership(self.gate)
            self._stack.callback(self.ownership.close)
            self.gate.begin_drain()  # Only after singleton acquisition; never a competitor's gate.
            self.listeners = service.ListenerRegistry(pins, daemon_policies=daemons)
            self._stack.callback(self.listeners.close)
            default_daemon._bindings(policy.default, self.listeners, policy.roles)
            self.resources = resources.FleetResourceGuard(policy.resources)
            self._stack.callback(self.resources.close)
            self.work = work_module.WorkController(policy.work, self.resources, policy.roles)
            self._stack.callback(self.work.close)
            self.host = activity.HostActivityGuard(policy.foreign)
            self.default = default_daemon.DefaultDaemonGuard(policy.default)
            self.api = GhLabelAPI(policy.operator_config, policy.gh_sha256)
            self.labels = labels_module.LabelController(policy.labels, self.gate, self.api)
            self.readiness = work_module.WorkReadiness(self.work, self.labels)
            self.coordinator = lifecycle.FleetCoordinator(self.gate, policy.roles, self.readiness,
                owner_uid=ROOT_UID, listener_registry=self.listeners, resource_guard=self.resources,
                host_activity_guard=self.host, default_daemon_guard=self.default, ownership=self.ownership)
            c, gate, registry, ownership = self.coordinator, self.gate, self.listeners, self.ownership

            def close_coordinator() -> None:
                # Rebind only shutdown's borrowed handles; never resume/repair a live graph.
                with c._mutex:
                    c.gate, c.listener_registry, c._singleton = gate, registry, ownership
                    c.close()

            self._stack.callback(close_coordinator)
            self._owned_coordinator, self._owned_gate = c, gate
            self._original = self._objects()
            self._authenticate = c.authenticate
            self._check()
        except BaseException:
            self._closed = True
            self._stack.close()
            raise

    def _objects(self) -> tuple[object, ...]:
        return (self.policy, self.gate, self.ownership, self.listeners, self.resources, self.work,
                self.host, self.default, self.api, self.labels, self.readiness, self.coordinator)

    def _check(self) -> None:
        _root()
        if self._closed or any(a is not b for a, b in zip(self._objects(), self._original, strict=True)):
            raise FleetUnavailable("original fleet assembly changed or closed")
        self.ownership.require(self.gate)
        p, c = self.policy, self.coordinator
        if (c.gate is not self.gate or c._singleton is not self.ownership or c._closed
                or c.owner_uid != ROOT_UID or self.gate.owner_uid != ROOT_UID or c.require_pre_main is not True
                or c.authenticate is not self._authenticate or c.listener_registry is not self.listeners
                or c.resource_guard is not self.resources or c.host_activity_guard is not self.host
                or c.default_daemon_guard is not self.default or c.readiness is not self.readiness
                or self.resources._closed or self.work.closed
                or self.resources.policy is not p.resources or self.work.resources is not self.resources
                or self.work.policy is not p.work or self.work.roles is not p.roles
                or self.host.policy is not p.foreign or self.default.profile is not p.default
                or self.readiness.work is not self.work or self.readiness.labels is not self.labels
                or self.labels.policy is not p.labels or self.labels.gate is not self.gate
                or self.labels.api is not self.api or self.api.directory != p.operator_config
                or self.api.pin != p.gh_sha256 or len(c.roles) != len(p.roles)
                or len(c.roles_by_name) != len(p.roles)
                or any(c.roles.get(r.uid) is not r or c.roles_by_name.get(r.name) is not r for r in p.roles)
                or self.listeners._closed or self.listeners._daemons is None
                or set(self.listeners._policies) != {r.name for r in p.roles}
                or set(self.listeners._daemons) != {r.name for r in p.roles}
                or any(self.listeners._policies[name] is not pin for name, pin in p.listener_pins)
                or any(self.listeners._daemons[name] is not profile for name, profile in p.private_daemons)):
            raise FleetUnavailable("concrete shared fleet binding changed")

    def _invoke(self, callback: Callable[[], Any]) -> Any:
        c = self._owned_coordinator
        with c._mutex:
            if self._maintenance is not None:
                raise FleetBusy("maintenance owns the assembly lifecycle")
            try:
                self._check()
                try:
                    return callback()
                finally:
                    self._check()
            except lifecycle.PeerDenied:
                raise  # A deliberate protocol refusal is not an OS/custody fault.
            except (FleetUnavailable, OSError):
                self._fail()
                raise FleetUnavailable("fleet assembly unavailable; reconcile original state") from None

    def dispatch(self, peer: lifecycle.Peer, request: dict[str, Any]) -> dict[str, Any]:
        """Dispatch only already-kernel-authenticated data; bind the graph around it."""
        return self._invoke(lambda: self._owned_coordinator.dispatch(peer, request))

    def poll(self) -> None:
        """Poll retained work/Worker cleanup with original graph checks."""
        self._invoke(self._owned_coordinator.poll)

    def _maintenance_ready(self) -> None:
        c = self._owned_coordinator
        if c.fatal is not None or c.jobs or c.work is not None:
            raise FleetBusy("tracked work or coordinator denial prevents maintenance")
        def stopped() -> None:
            for role in self.policy.roles:
                raw = self.work._tool("ctl", (work_module._TOOLS["ctl"], "--system", "--no-ask-password",
                    "show", role.unit, "--all", "--no-pager", "--property=" + ",".join(sorted(_STOP_FIELDS))))
                _stopped_unit(raw, role.unit)
                c._check(self.listeners.require_stopped, role)
        def readiness() -> None:
            stopped()
            c._check(self.readiness.before_work)
            stopped()
        c._ready(readiness)

    @contextmanager
    def maintenance(self, *, not_after_utc: int) -> Iterator[MaintenanceWindow]:
        """Hold stopped-fleet exclusion; never stop, update or resume services.

        Only a protected same-process updater may use this API. Its caller must
        separately validate update bytes/pins and preserve uncertain outputs.
        """
        c, gate = self._owned_coordinator, self._owned_gate
        with c._mutex:
            self._check()
            if self._maintenance is not None: raise FleetBusy("maintenance already held")
            clocks = _clock()
            if type(not_after_utc) is not int or not clocks[0] < not_after_utc <= clocks[0] + 3600:
                raise FleetUnavailable("explicit maintenance expiry within one hour required")
            entered = False
            try:
                with gate._transition():
                    if not gate._drained() or c.jobs or c.work is not None:
                        raise FleetBusy("maintenance requires drain and no tracked work")
                    with gate._lease(exclusive=True) as lease:
                        window = MaintenanceWindow(self, lease, not_after_utc, clocks)
                        self._maintenance = window
                        try:
                            window.require()
                            entered = True
                            yield window
                            window.require()
                        finally:
                            window._closed = True
                            self._maintenance = None
            except BaseException as exc:
                # Drain only after releasing the transition mutex; it is not reentrant.
                if entered or not isinstance(exc, FleetBusy): self._fail()
                raise

    def _fail(self) -> None:
        """Latch denial on the original graph without releasing tracked work."""
        with self._owned_coordinator._mutex:
            self._owned_coordinator.fatal = "fleet assembly requires reconciliation"
            try:
                self._owned_gate.begin_drain()
            except BaseException:
                pass  # Fatal state still requires the listener owner to stop.

    def handle_connection(self, connection: socket.socket, *,
                          check_transport: Callable[[], None] | None = None) -> None:
        """One bounded exchange; expiry or an oversized reply never ACKs work."""
        deadline = time.monotonic() + launch.BROKER_TIMEOUT
        with ExitStack() as stack:
            try:
                peer = stack.enter_context(lifecycle.socket_peer(connection))
                def authorize() -> None:
                    c = self._owned_coordinator
                    if peer.uid != c.owner_uid and peer.uid not in c.roles:
                        raise lifecycle.PeerDenied("unknown fleet peer")
                self._invoke(authorize)
                request = lifecycle.read_request(connection)
                if time.monotonic() >= deadline:
                    raise FleetUnavailable("exchange deadline expired before dispatch")
                response = {"ok": True, **self.dispatch(peer, request)}
            except (ValueError, PermissionError, FleetBusy, FleetUnavailable) as exc:
                # Fixed wire codes even when a backend raises a derived exception.
                code = next(kind.__name__ for kind in (PermissionError, ValueError, FleetBusy, FleetUnavailable)
                    if isinstance(exc, kind))
                response = {"ok": False, "error": code}
            try:
                # The concrete server supplies its original endpoint check here,
                # before any reply, not only after handle_connection has ACKed.
                if check_transport is not None:
                    check_transport()
            except (OSError, FleetUnavailable):
                self._fail()
                response = {"ok": False, "error": "FleetUnavailable"}
            try:
                raw = (json.dumps(response, separators=(",", ":"), allow_nan=False) + "\n").encode()
                if len(raw) > lifecycle.MAX_FRAME:
                    raise ValueError("oversized reply")
            except (TypeError, ValueError, RecursionError):
                self._fail()
                raw = b'{"ok":false,"error":"FleetUnavailable"}\n'
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._fail()
                raise FleetUnavailable("expired exchange: admission service must stop")
            try:
                connection.settimeout(remaining)
                connection.sendall(raw)
            except OSError:
                pass  # No cancellation/retry; only tracked lifetime owns the lease.
            if time.monotonic() >= deadline:
                self._fail()
            if self._owned_coordinator.fatal is not None:
                raise FleetUnavailable("fatal assembly: admission service must stop")

    def close(self) -> None:
        """Persist drain and close original owned observers, never stop work/labels."""
        with self._owned_coordinator._mutex:
            if self._maintenance is not None:
                raise FleetBusy("maintenance owns the assembly lifecycle")
            if self._closed:
                return
            self._closed = True
            try:
                self._owned_gate.begin_drain()
            finally:
                self._stack.close()

    def __enter__(self) -> FleetAssembly:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()
