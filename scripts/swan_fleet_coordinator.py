#!/usr/bin/env python3
"""Privileged fleet lifecycle and bounded Linux Unix-socket protocol.

Not installed or a standalone admission service. A deployment must supply the
root-owned role configuration and a real bounded Readiness adapter, including
resource/daemon/descendant checks and a tracked work launcher. There is no
default-success adapter. Existing runner hooks remain unchanged.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import select
import socket
import struct
import sys
import threading
import time
from typing import TYPE_CHECKING, Any, Callable, Iterator, Protocol, Sequence

from swan_fleet_gate import FleetBusy, FleetGate, FleetUnavailable, Lease

if TYPE_CHECKING:
    from swan_fleet_identity import ProcessIdentity, RoleIdentity


MAX_FRAME = 4096
FRAME_TIMEOUT = 2.0
SO_PEERPIDFD = 77  # Linux UAPI asm-generic/socket.h; no PID-only fallback.


class PeerDenied(PermissionError):
    """Expected protocol authorization refusal, not an OS/custody failure."""


class CoordinatorOwnership:
    """Single-use same-process singleton custody for staged guard construction.

    Acquisition does not touch drain state. Deployment must be in the host
    network namespace; a changed namespace cannot consume this ownership.
    """

    def __init__(self, gate: FleetGate):
        if type(gate) is not FleetGate or sys.platform != "linux" or os.geteuid() != gate.owner_uid:
            raise FleetUnavailable("singleton requires the Linux gate owner")
        gate._check_directory()
        self._gate, self._root, self._pid = gate, gate.root, os.getpid()
        self._owner = gate.owner_uid
        self._namespace = self._netns()
        self._name = b"\0c-models-fleet-" + hashlib.sha256(os.fsencode(gate.root)).hexdigest().encode("ascii")
        self._socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._claimed = self._closed = False
        try:
            self._socket.set_inheritable(False)
            self._socket.bind(self._name)
            info = os.fstat(self._socket.fileno())
            self._descriptor = (info.st_dev, info.st_ino)
        except BaseException as exc:
            self.close()
            raise FleetUnavailable("coordinator singleton unavailable") from exc

    @staticmethod
    def _netns() -> tuple[int, int]:
        info = os.stat("/proc/thread-self/ns/net")
        return info.st_dev, info.st_ino

    def claim(self, gate: FleetGate) -> None:
        """Transfer once; rejection leaves the original owner's handle untouched."""
        if self._claimed:
            raise FleetUnavailable("singleton ownership already transferred")
        self.require(gate)
        self._claimed = True

    def require(self, gate: FleetGate) -> None:
        """Recheck retained original ownership without transferring it again."""
        if (self._closed or gate is not self._gate or gate.root != self._root
                or os.getpid() != self._pid or os.geteuid() != self._owner
                or gate.owner_uid != self._owner or self._netns() != self._namespace):
            raise FleetUnavailable("singleton transfer identity rejected")
        info = os.fstat(self._socket.fileno())
        if ((info.st_dev, info.st_ino) != self._descriptor
                or self._socket.getsockname() != self._name or self._socket.get_inheritable()):
            raise FleetUnavailable("singleton descriptor changed")
        gate._check_directory()

    def close(self) -> None:
        """Close only this process's socket descriptor, never gate state or work."""
        if not self._closed:
            self._closed = True
            self._socket.close()

    def __enter__(self) -> CoordinatorOwnership:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


@dataclass(frozen=True)
class Peer:
    """Kernel socket peer, with its pidfd held through request authentication."""

    pid: int
    uid: int
    gid: int
    pidfd: int


@contextmanager
def socket_peer(connection: socket.socket) -> Iterator[Peer]:
    """Bind credentials to the connected process, not a possibly recycled PID."""
    descriptor = None
    try:
        if sys.platform != "linux" or connection.family != socket.AF_UNIX:
            raise FleetUnavailable("fleet protocol requires Linux Unix sockets")
        descriptor = connection.getsockopt(socket.SOL_SOCKET, SO_PEERPIDFD)
        os.set_inheritable(descriptor, False)
        pid, uid, gid = struct.unpack("iII", connection.getsockopt(
            socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("iII")))
        pid_lines = [line.split()[1:] for line in
                     Path(f"/proc/thread-self/fdinfo/{descriptor}").read_text().splitlines()
                     if line.startswith("Pid:")]
        if pid < 1 or pid_lines != [[str(pid)]] or select.select([descriptor], [], [], 0)[0]:
            raise FleetUnavailable("socket peer has exited or its identity is unavailable")
        yield Peer(pid, uid, gid, descriptor)
    except OSError as exc:
        raise FleetUnavailable(f"kernel peer identity unavailable: {exc}") from exc
    finally:
        if descriptor is not None:
            os.close(descriptor)


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate protocol key")
        result[key] = value
    return result


def read_request(connection: socket.socket) -> dict[str, Any]:
    """Read one bounded JSON frame; reject trailing data in the received bytes.

    The connection handles only this request. Delayed additional bytes cannot
    be diagnosed without waiting for EOF and never become a second request.
    """
    deadline = time.monotonic() + FRAME_TIMEOUT
    data = bytearray()
    try:
        while b"\n" not in data and len(data) <= MAX_FRAME:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise FleetUnavailable("fleet protocol deadline expired")
            connection.settimeout(remaining)
            block = connection.recv(MAX_FRAME + 1 - len(data))
            if not block:
                break
            data.extend(block)
        if len(data) > MAX_FRAME or not data.endswith(b"\n") or data.count(b"\n") != 1:
            raise ValueError("invalid or oversized fleet protocol frame")
        value = json.loads(data, object_pairs_hook=_unique_object,
                           parse_constant=lambda _value: (_ for _ in ()).throw(
                               ValueError("nonfinite protocol value")))
        if not isinstance(value, dict):
            raise ValueError("fleet protocol requires an object")
        if not isinstance(value.get("action"), str):
            raise ValueError("fleet protocol requires a string action")
        return value
    except RecursionError as exc:
        raise ValueError("fleet protocol nesting exceeds decoder bounds") from exc
    except (OSError, UnicodeError) as exc:
        raise FleetUnavailable(f"cannot read fleet protocol frame: {exc}") from exc


class Lifetime(Protocol):
    """False liveness means proven exit; unavailable identity must raise."""

    pid: int

    def is_alive(self) -> bool: ...
    def close(self) -> None: ...


class AdmissionLifetime(Lifetime, Protocol):
    """A CI identity additionally retains original ancestors through readiness."""

    def admission_processes(self) -> tuple[ProcessIdentity, ...]: ...
    def finish_admission(self) -> None: ...


class ListenerProvenance(Protocol):
    """Privileged, memory-only invocation preparation and retained Listener history."""

    def prepare(self, peer: Peer, role: Any) -> None: ...
    def register(self, peer: Peer, role: Any) -> None: ...
    def require(self, role: Any, worker: AdmissionLifetime) -> None: ...
    def require_idle(self, role: Any) -> None: ...
    def close(self) -> None: ...


class ResourceReadiness(Protocol):
    """Borrowed mandatory resource guard; real deployment uses FleetResourceGuard.

    No default-success implementation. Test doubles are explicit non-native
    evidence. Callers retain the guard until after coordinator shutdown.
    """

    def require_roles(self, roles: tuple[RoleIdentity, ...]) -> None: ...


class HostActivityReadiness(Protocol):
    """Mandatory fresh host-idle predicate; production uses HostActivityGuard.

    Observations do not reserve work. The existing gate/leases and independently
    tracked operator work remain required. Explicit test doubles are not native
    host-activity evidence. No idle check is made while tracked work is alive.
    """

    def require_idle(self) -> None: ...


class DefaultDaemonReadiness(Protocol):
    """Mandatory fresh foreign-container check against the actual private roles.

    Production uses DefaultDaemonGuard. Explicit test doubles do not establish
    native default-Docker acceptance. No observation is cached across calls.
    """

    def require_idle(self, registry: Any, roles: tuple[RoleIdentity, ...]) -> None: ...


class Readiness(Protocol):
    """Required bounded privileged integration, never supplied by a CI client.

    Each method raises FleetBusy for known live work/residue, FleetUnavailable
    for unknown state. after_* must census all surviving descendants/containers,
    not just the leader. launch_work must start a fixed-policy tracked service
    excluding control resources; failure may mean a process already exists.
    before_work also requires operator-side compute-label withdrawal evidence.
    before_ci receives a WorkerIdentity with its original admission_processes()
    held and rechecked. Authenticate the persistent service baseline separately;
    ancestry alone is not protected-runtime provenance. The coordinator calls
    finish_admission() after this callback, still under the gate transition.
    Every predicate returns exactly None on success; launch_work alone returns
    a tracked lifetime. The separate resource guard brackets each predicate.
    finish_work runs only after all after_work cleanup predicates pass, still
    holding EX. It may retire only the original empty terminal service record.
    Lifetime.close and broker shutdown must never stop live or uncertain work.
    """

    def startup(self) -> None: ...
    def before_ci(self, role: Any, identity: AdmissionLifetime) -> None: ...
    def after_ci(self, role: Any, identity: Lifetime) -> None: ...
    def before_work(self) -> None: ...
    def launch_work(self, argv: list[str]) -> Lifetime: ...
    def after_work(self, identity: Lifetime) -> None: ...
    def finish_work(self, identity: Lifetime) -> None: ...
    def before_resume(self) -> None: ...
    def drain_admission(self, coordinator: FleetCoordinator) -> None: ...
    def resume_admission(self, coordinator: FleetCoordinator) -> None: ...


@dataclass
class ActiveLease:
    lease: Lease
    identity: Lifetime | None
    role: Any = None


class FleetCoordinator:
    """Default to direct pre-main admission and retain leases through cleanup.

    The verb/peer does not attest timing. Protected launch must force the pinned
    startup hook before Worker Main. require_pre_main=False is legacy diagnostic
    compatibility, never the production admission profile.
    """

    def __init__(self, gate: FleetGate, roles: Sequence[Any], readiness: Readiness,
                 *, authenticate: Callable | None = None, owner_uid: int = 0,
                 require_pre_main: bool = True, listener_registry: ListenerProvenance | None = None,
                 resource_guard: ResourceReadiness | None = None,
                 host_activity_guard: HostActivityReadiness | None = None,
                 default_daemon_guard: DefaultDaemonReadiness | None = None,
                 ownership: CoordinatorOwnership | None = None):
        if sys.platform != "linux" or os.geteuid() != owner_uid or gate.owner_uid != owner_uid:
            raise FleetUnavailable("coordinator requires the privileged state owner on Linux")
        if type(require_pre_main) is not bool:
            raise FleetUnavailable("pre-main mode must be an explicit Boolean")
        if not require_pre_main and owner_uid == 0:
            raise FleetUnavailable("privileged coordinator cannot use legacy late-hook admission")
        self.require_pre_main = require_pre_main
        for method in ("startup", "before_ci", "after_ci", "before_work", "launch_work",
                       "after_work", "finish_work", "before_resume", "drain_admission", "resume_admission"):
            if not callable(getattr(readiness, method, None)):
                raise FleetUnavailable(f"missing readiness adapter: {method}")
        self.roles = {role.uid: role for role in roles}
        if (len(self.roles) != len(roles) or len({role.name for role in roles}) != len(roles)
                or any(type(role.uid) is not int or role.uid <= 0 or role.uid == owner_uid
                       for role in roles)):
            raise FleetUnavailable("role UIDs/names must be unique non-operator identities")
        if roles and any(not callable(getattr(listener_registry, method, None))
                         for method in ("prepare", "register", "require", "require_idle", "close")):
            raise FleetUnavailable("CI roles require a complete listener provenance registry")
        if resource_guard is None or not callable(getattr(resource_guard, "require_roles", None)):
            raise FleetUnavailable("coordinator requires an explicit resource guard")
        self.resource_guard = resource_guard
        if host_activity_guard is None or not callable(getattr(host_activity_guard, "require_idle", None)):
            raise FleetUnavailable("coordinator requires an explicit host activity guard")
        self.host_activity_guard = host_activity_guard
        if default_daemon_guard is None or not callable(getattr(default_daemon_guard, "require_idle", None)):
            raise FleetUnavailable("coordinator requires an explicit default daemon guard")
        self.default_daemon_guard = default_daemon_guard
        self.listener_registry = listener_registry
        self.roles_by_name = {role.name: role for role in roles}
        if authenticate is None:
            from swan_fleet_identity import authenticate_peer
            authenticate = authenticate_peer
        self.authenticate = authenticate
        self.gate = gate
        self.readiness = readiness
        self.owner_uid = owner_uid
        self.jobs: dict[str, ActiveLease] = {}
        self.work: ActiveLease | None = None
        self.fatal: str | None = None
        self._closed = False
        self._mutex = threading.RLock()
        # Accept only an original single-use owner, not a caller Boolean or fd.
        candidate = CoordinatorOwnership(gate) if ownership is None else ownership
        if type(candidate) is not CoordinatorOwnership:
            raise FleetUnavailable("concrete coordinator ownership required")
        try:
            candidate.claim(gate)
        except BaseException:
            if ownership is None:
                candidate.close()
            raise  # Never close another coordinator's rejected/claimed token.
        self._singleton = candidate
        try:
            gate.begin_drain()  # Also after broker death; no automatic resume.
            try:
                self._idle_ready(readiness.startup)
            except FleetBusy:
                pass  # Serve denied status/drain; resume must recheck everything.
        except BaseException as exc:
            self._singleton.close()
            raise FleetUnavailable(f"cannot initialize coordinator: {exc}") from exc

    def _fault(self, exc: BaseException) -> FleetUnavailable:
        self.fatal = f"{type(exc).__name__}: {exc}"
        try:
            self.gate.begin_drain()
        except BaseException:
            pass  # Fatal state always denies, even if storage refuses denial.
        return FleetUnavailable(f"fatal coordinator state; restart/reconcile required: {self.fatal}")

    @staticmethod
    def _check(callback: Callable, *args: Any) -> None:
        try:
            if callback(*args) is not None:
                raise FleetUnavailable("readiness returned an unexpected value")
        except FleetBusy:
            raise
        except Exception as exc:
            raise FleetUnavailable(f"readiness unavailable: {exc}") from exc

    def _resources(self) -> None:
        try:
            self._singleton.require(self.gate)
            self._check(self.resource_guard.require_roles, tuple(self.roles.values()))
        except FleetBusy as exc:
            raise FleetUnavailable("resource guard did not establish its required limits") from exc

    def _ready(self, callback: Callable, *args: Any) -> None:
        """Bracket a complete readiness predicate, never replacing its other checks."""
        self._resources()
        self._check(self.host_activity_guard.require_idle)
        self._check(self.default_daemon_guard.require_idle, self.listener_registry, tuple(self.roles.values()))
        self._check(callback, *args)
        self._check(self.default_daemon_guard.require_idle, self.listener_registry, tuple(self.roles.values()))
        self._check(self.host_activity_guard.require_idle)
        self._resources()

    def _idle_ready(self, callback: Callable, *args: Any, roles: Sequence[Any] | None = None) -> None:
        """Reconcile only idle roles around remaining readiness, inside resource checks."""
        selected = tuple(self.roles.values()) if roles is None else tuple(roles)

        def reconciled() -> None:
            for role in selected:
                self._check(self._listener_call, "require_idle", role)
            self._check(callback, *args)
            for role in selected:
                self._check(self._listener_call, "require_idle", role)

        self._ready(reconciled)

    def dispatch(self, peer: Peer, request: dict[str, Any]) -> dict[str, Any]:
        """Dispatch already-kernel-authenticated peer data, never client identity."""
        with self._mutex:
            if self._closed:
                raise FleetUnavailable("coordinator is closed")
            action = request.get("action")
            if (not isinstance(action, str)
                    or action not in {"status", "ci-pre-main", "ci-start", "ci-completed", "drain", "resume", "work",
                                      "listener-prepare", "listener-launch"}):
                raise ValueError("unknown fleet action")
            fields = {"work": {"action", "argv"}, "listener-prepare": {"action", "role"}}
            if set(request) != fields.get(action, {"action"}):
                raise ValueError("unexpected fleet protocol fields")
            role = self.roles.get(peer.uid)
            if peer.uid != self.owner_uid and role is None:
                raise PeerDenied("peer is not a configured operator or runner")
            if action in {"drain", "resume", "work", "listener-prepare"} and peer.uid != self.owner_uid:
                raise PeerDenied("operator credentials required")
            if (action.startswith("ci-") or action == "listener-launch") and role is None:
                raise PeerDenied("configured runner credentials required")
            if action == "listener-prepare":
                if not isinstance(request["role"], str) or request["role"] not in self.roles_by_name:
                    raise ValueError("unknown preparation role")
                role = self.roles_by_name[request["role"]]
            if action == "ci-start" and self.require_pre_main:
                raise PeerDenied("pre-main admission required; late job hook cannot acquire a lease")
            if self.fatal is not None and action != "status":
                raise FleetUnavailable(f"fatal coordinator state: {self.fatal}")
            try:
                if action == "status":
                    return {"fatal": self.fatal, "jobs": sorted(self.jobs),
                            "work": self.work is not None, **self.gate.status()}
                if action == "listener-prepare":
                    self._check(self._listener_call, "prepare", peer, role)
                elif action == "listener-launch":
                    self._check(self._listener_call, "register", peer, role)
                elif action == "drain":
                    self.gate.begin_drain()
                    self._check(self.readiness.drain_admission, self)
                elif action == "resume":
                    self._check(self.readiness.resume_admission, self)
                elif action == "ci-start":
                    self._start(peer, role)
                elif action == "ci-pre-main":
                    self._start(peer, role, require_worker_peer=True)
                elif action == "ci-completed":
                    self._completed(peer, role)
                else:
                    self._work(request["argv"])
                return {"accepted": True}
            except FleetBusy:
                raise
            except (FleetUnavailable, OSError) as exc:
                raise self._fault(exc) from exc

    def _listener_call(self, method: str, *args: Any) -> None:
        if self.listener_registry is None:
            raise FleetUnavailable("listener provenance is unavailable")
        if getattr(self.listener_registry, method)(*args) is not None:
            raise FleetUnavailable("listener provenance returned an unexpected value")

    def _start(self, peer: Peer, role: Any, *, require_worker_peer: bool = False) -> None:
        if role.name in self.jobs:
            raise FleetBusy("role already has an admitted Worker")
        identity = self.authenticate(peer.pid, peer.uid, peer.gid, role, peer_pidfd=peer.pidfd)

        def finish_admission() -> None:
            try:
                result = identity.finish_admission()
            except Exception as exc:
                # A handoff failure is unknown identity, not a retriable host
                # resource wait, even if an adapter uses the wrong exception.
                raise FleetUnavailable("admission identity handoff failed") from exc
            if result is not None:
                raise FleetUnavailable("admission handoff returned an unexpected value")

        def before_admission() -> None:
            self._check(self._listener_call, "require", role, identity)
            self._ready(self.readiness.before_ci, role, identity)
            self._check(self._listener_call, "require", role, identity)
            # Fail closed when a deployment uses an old/incomplete identity
            # adapter. The hook cannot be acknowledged after a stale chain check.
            self._check(finish_admission)

        try:
            if require_worker_peer and (type(identity.pid) is not int or identity.pid != peer.pid):
                raise FleetUnavailable("pre-main admission requires the Worker itself as socket peer")
            lease = self.gate.admit_ci(before_admission)
        except BaseException:
            identity.close()
            raise
        self.jobs[role.name] = ActiveLease(lease, identity, role)

    def _completed(self, peer: Peer, role: Any) -> None:
        active = self.jobs.get(role.name)
        if active is None:
            raise FleetBusy("role has no admitted Worker")
        candidate = self.authenticate(peer.pid, peer.uid, peer.gid, role, peer_pidfd=peer.pidfd)
        try:
            if any(getattr(candidate, field) != getattr(active.identity, field)
                   for field in ("pid", "starttime", "boot_id", "invocation_id")):
                raise PermissionError("completion does not belong to admitted Worker")
        finally:
            candidate.close()
        # Advisory only: neither this hook nor client disconnection releases it.

    def _work(self, argv: Any) -> None:
        if (not isinstance(argv, list) or not argv or len(argv) > 128
                or any(not isinstance(value, str) or not value or "\0" in value for value in argv)
                or sum(len(value.encode()) for value in argv) > 2048):
            raise ValueError("work requires a bounded nonempty argument vector")
        if self.work is not None:
            raise FleetBusy("independent work already reserved")
        lease = self.gate.reserve_work(lambda: self._idle_ready(self.readiness.before_work))
        self.work = ActiveLease(lease, None)
        try:
            self.work.identity = self.readiness.launch_work(argv)
            if self.work.identity is None:
                raise FleetUnavailable("work launcher returned no tracked lifetime")
            self._resources()
        except BaseException as exc:
            # A failed acknowledgement can still leave a live scope. Retain EX.
            raise self._fault(exc) from exc

    def poll(self) -> None:
        """Only proven exit AND empty role/work resources can release a lease."""
        with self._mutex:
            if self.fatal is not None or self._closed:
                return
            try:
                self._resources()
            except BaseException as exc:
                raise self._fault(exc) from exc
            active: list[tuple[str | None, ActiveLease]] = list(self.jobs.items())
            if self.work is not None:
                active.append((None, self.work))
            for name, record in active:
                try:
                    if record.identity is None:
                        raise FleetUnavailable("lease has no authenticated lifetime")
                    alive = record.identity.is_alive()
                    if type(alive) is not bool:
                        raise FleetUnavailable("unknown lifetime state")
                    if alive:
                        continue
                    if name is None:
                        self._idle_ready(self.readiness.after_work, record.identity)
                        self._check(self.readiness.finish_work, record.identity)
                    else:
                        self._idle_ready(self.readiness.after_ci, record.role, record.identity,
                                         roles=(record.role,))
                    record.identity.close()
                    record.lease.close()
                except FleetBusy:
                    continue
                except BaseException as exc:
                    raise self._fault(exc) from exc
                if name is None:
                    self.work = None
                else:
                    del self.jobs[name]

    def handle_connection(self, connection: socket.socket) -> None:
        """One bounded request; failed delivery does not revoke an admitted job."""
        try:
            with socket_peer(connection) as peer:
                response = {"ok": True, **self.dispatch(peer, read_request(connection))}
        except (ValueError, PermissionError, FleetBusy, FleetUnavailable) as exc:
            response = {"ok": False, "error": "PermissionError" if isinstance(exc, PeerDenied) else type(exc).__name__}
        try:
            connection.sendall((json.dumps(response, separators=(",", ":")) + "\n").encode())
        except OSError:
            pass  # Worker lifetime, not the hook socket, owns the lease.
        if self.fatal is not None:
            raise FleetUnavailable("fatal coordinator: admission service must stop")

    def close(self) -> None:
        """Withdraw admission before releasing broker-owned handles at shutdown."""
        with self._mutex:
            if self._closed:
                return
            failures = []
            try:
                self.gate.begin_drain()
            except BaseException as exc:
                failures.append(exc)
            finally:
                self._closed = True
                for record in [*self.jobs.values(), *([self.work] if self.work else [])]:
                    for handle in (record.identity, record.lease):
                        if handle is not None:
                            try:
                                handle.close()
                            except BaseException as exc:
                                failures.append(exc)
                if self.listener_registry is not None:
                    try:
                        self.listener_registry.close()
                    except BaseException as exc:
                        failures.append(exc)
                self._singleton.close()
            if failures:
                raise FleetUnavailable("coordinator shutdown incomplete: " + str(failures[0]))
