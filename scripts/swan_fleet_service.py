#!/usr/bin/env python3
"""Root-prepared, retained Listener provenance; not a complete Readiness adapter.

No CLI, installation or serialized adoption. Registry calls belong to the
coordinator lock. Native observation requires the root broker's host namespaces.
Client requests select a configured role only; policy paths/pins come from root.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
import hashlib
import os
from pathlib import Path, PurePosixPath
import re
from types import MappingProxyType
from typing import TYPE_CHECKING, Callable, Iterator, Mapping

import swan_fleet_account_census as account
from swan_fleet_gate import FleetBusy, FleetUnavailable
import swan_fleet_identity as identity
import swan_fleet_launch as launch
import swan_fleet_policy as policy
import swan_fleet_private_daemon as private

if TYPE_CHECKING:
    from swan_fleet_coordinator import AdmissionLifetime, Peer


@dataclass(frozen=True)
class StartObservation:
    """Immutable result of one independent protected startup observation."""

    configured: identity.RoleIdentity
    pin: launch.FilePin
    role: launch.LaunchRole
    config: launch.LaunchPolicy
    unit_text: str
    invocation_id: str
    context: account.Context
    process: identity.ProcessIdentity
    listener: identity.ExecutableIdentity
    listener_sha256: str


@dataclass(frozen=True)
class _AccountContext:
    context: account.Context
    baseline: identity.ProcessIdentity | None
    daemon: private.PrivatePolicy
    check: Callable[[], None]


def _overlap(left: str, right: str) -> bool:
    return left == right or left.startswith(right + "/") or right.startswith(left + "/")


def _daemon_paths(profile: private.PrivatePolicy) -> tuple[str, ...]:
    return (profile.docker.socket, profile.docker.data_root, profile.exec_root,
            profile.config, profile.pidfile)


def _daemon_map(profiles: Mapping[str, private.PrivatePolicy], names: set[str]) -> dict[str, private.PrivatePolicy]:
    result = dict(profiles)
    if set(result) != names:
        raise FleetUnavailable("daemon policy map must cover exactly the protected roles")
    previous = []
    for value in result.values():
        if type(value) is not private.PrivatePolicy:
            raise FleetUnavailable("typed private daemon policy required")
        private._policy(value)
        if value.docker.socket_gid == 0:
            raise FleetUnavailable("production daemon policy requires a dedicated positive role GID")
        for other in previous:
            if (value.docker.socket_gid == other.docker.socket_gid
                    or value.docker.unit == other.docker.unit
                    or value.docker.engine_id == other.docker.engine_id
                    or _overlap(value.cgroup_parent, other.cgroup_parent)
                    or any(_overlap(left, right) for left in _daemon_paths(value)
                           for right in _daemon_paths(other))):
                raise FleetUnavailable("private daemon roles share identity, scope, GID or paths")
        previous.append(value)
    return result


def _bind_daemon(profile: private.PrivatePolicy, cfg: launch.LaunchPolicy,
                 role: launch.LaunchRole, context: account.Context) -> None:
    namespaces = {name: (dev, ino) for name, dev, ino in cfg.host_namespaces}
    if (profile.docker.socket != cfg.docker_socket or profile.docker.socket_gid != role.gid
            or profile.docker.socket_gid <= 0 or profile.host_context != context
            or profile.docker.boot_id != cfg.host_boot_id or context[0] != cfg.host_boot_id
            or profile.cgroup_namespace != namespaces.get("cgroup")
            or str(PurePosixPath(role.cgroup).parent) != profile.cgroup_parent
            or profile.docker.unit == role.unit or profile.docker.cgroup == role.cgroup):
        raise FleetUnavailable("private daemon policy differs from protected runner role/context")
    if any(_overlap(path, root) for path in _daemon_paths(profile)
           for root in (role.install_root, cfg.home, cfg.temporary_root, cfg.work_root)):
        raise FleetUnavailable("private daemon paths overlap a runner-owned tree")


def _reconcile_private(role: identity.RoleIdentity, source: _AccountContext,
                       expected: tuple[identity.ProcessIdentity, ...]) -> None:
    for index in range(2):
        source.check()
        if account.require_account_baseline(role.uid, expected, expected_context=source.context) is not None:
            raise FleetUnavailable("account reconciliation returned an unexpected value")
        source.check()
        if index == 0:
            result = private.observe_private_daemon(source.daemon, role_baseline=expected)
            if (type(result) is not private.PrivateObservation or type(result.docker) is not private.DockerObservation
                    or type(result.docker.containers) is not tuple
                    or result.docker.engine_id != source.daemon.docker.engine_id
                    or result.docker.engine_version != source.daemon.docker.engine_version
                    or result.config_sha256 != source.daemon.config_sha256
                    or result.containerd_config_sha256 != source.daemon.containerd_config_sha256):
                raise FleetUnavailable("private daemon returned an unexpected observation")
            if result.docker.containers:
                raise FleetBusy("private role has all-state container residue")


def _namespace(pid: int, name: str) -> tuple[int, int]:
    info = os.stat(f"/proc/{pid}/ns/{name}")
    return info.st_dev, info.st_ino


def _host_context(cfg: launch.LaunchPolicy) -> account.Context:
    if os.getresuid() != (0, 0, 0) or os.getresgid() != (0, 0, 0):
        raise FleetUnavailable("native launch observer requires the root broker")
    if launch._kernel_text("/proc/sys/kernel/random/boot_id").strip() != cfg.host_boot_id:
        raise FleetUnavailable("launch observation boot changed")
    for name, dev, ino in cfg.host_namespaces:
        if launch._namespace(name) != (dev, ino) or _namespace(1, name) != (dev, ino):
            raise FleetUnavailable("broker is not in the prepared host namespaces")
    if launch._namespace("mnt") != _namespace(1, "mnt"):
        raise FleetUnavailable("broker host mount namespace required")
    return cfg.host_boot_id, launch._namespace("mnt"), launch._namespace("pid")


def _process_context(process: identity.ProcessIdentity, cfg: launch.LaunchPolicy,
                     role: launch.LaunchRole, *, preparing: bool, starting: bool) -> None:
    expected_uid, expected_gid = (0, 0) if preparing else (role.uid, role.gid)
    if (process.ppid != 1 or process.starttime < 1 or process.uids != (expected_uid,) * 4
            or process.gids != (expected_gid,) * 4 or process.cgroup != role.cgroup):
        raise FleetUnavailable("service process credentials/parent/cgroup rejected")
    if any(_namespace(process.pid, name) != (dev, ino) for name, dev, ino in cfg.host_namespaces):
        raise FleetUnavailable("service process namespace changed")
    status = launch._kernel_text(f"/proc/{process.pid}/status")
    fields = {}
    for line in status.splitlines():
        key, separator, value = line.partition(":")
        if not separator or key in fields:
            raise FleetUnavailable("malformed service kernel status")
        fields[key] = value.strip()
    if identity._status_ids(status) != (process.uids, process.gids) or fields.get("TracerPid") != "0":
        raise FleetUnavailable("service credentials/tracer changed")
    groups = fields.get("Groups", "").split()
    if any(not value.isascii() or not value.isdecimal() or int(value) != expected_gid for value in groups):
        raise FleetUnavailable("service supplementary groups rejected")
    if starting and (fields.get("Threads") != "1" or launch._kernel_text(
            f"/proc/{process.pid}/task/{process.pid}/children").strip()):
        raise FleetUnavailable("startup process has threads or children")
    if not preparing and (fields.get("NoNewPrivs") != "1" or fields.get("Seccomp") != "2"
            or any(fields.get(key) != "0" * 16 for key in ("CapInh", "CapPrm", "CapEff", "CapBnd", "CapAmb"))):
        raise FleetUnavailable("service capability or sandbox state rejected")
    if launch._kernel_text("/proc/sys/kernel/yama/ptrace_scope").strip() != "1":
        raise FleetUnavailable("service tracing/attachment profile changed")


def _command(pid: int) -> tuple[str, ...]:
    fd = os.open(f"/proc/{pid}/cmdline", os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        raw = policy._read_bytes(fd, 8192)
    finally:
        os.close(fd)
    if not raw or not raw.endswith(b"\0"):
        raise FleetUnavailable("service command line unavailable")
    return tuple(raw[:-1].decode("ascii").split("\0"))


def _held(probe: identity.IdentityProbe, fd: int, descriptor: tuple[int, int], pid: int) -> None:
    if (probe.pidfd_identity(fd) != descriptor or probe.pidfd_alive(fd) is not True
            or probe.pidfd_pid(fd) != pid):
        raise FleetUnavailable("original service peer lifetime changed")


def _observe(peer: Peer, configured: identity.RoleIdentity, pin: launch.FilePin,
             *, preparing: bool) -> tuple[StartObservation, int, tuple[int, int]]:
    """Independent privileged observer; tests may replace this boundary, clients cannot."""
    if os.geteuid() != 0:
        raise FleetUnavailable("native launch observer requires root")
    identity._validate_role(configured)
    probe = identity.LinuxIdentityProbe()
    fd = probe.duplicate_pidfd(peer.pidfd)
    try:
        descriptor = probe.pidfd_identity(fd)
        _held(probe, fd, descriptor, peer.pid)
        with launch._prepared(Path(pin.path), pin.sha256) as (plan, cfg, executable, _root, checks):
            role = plan.role
            if ((configured.name, configured.uid, configured.unit, configured.cgroup,
                 configured.worker_executable) != (role.name, role.uid, role.unit, role.cgroup,
                                                  f"{role.install_root}/bin/Runner.Worker")):
                raise FleetUnavailable("launch policy does not match configured CI role")
            if (peer.uid, peer.gid) != ((0, 0) if preparing else (role.uid, role.gid)):
                raise FleetUnavailable("wrong launch phase peer credentials")
            context = _host_context(cfg)
            process = probe.process(peer.pid)
            _process_context(process, cfg, role, preparing=preparing, starting=True)
            argv = (cfg.python.path, "-I", "-S", f"{launch.HELPER_ROOT}/swan_fleet_launch.py",
                    "--policy", pin.path, "--sha256", pin.sha256)
            if preparing:
                argv += ("--prepare-start",)
            if (process.executable.path != cfg.python.path or _command(peer.pid) != argv
                    or probe.worker_digest(peer.pid, process.executable) != cfg.python.sha256):
                raise FleetUnavailable("isolated service bootstrap does not match protected command")
            invocation = launch._service_binding(role, plan.unit_text, process, preparing=preparing)
            listener = identity._executable(plan.argv[0], os.fstat(executable))
            os.lseek(executable, 0, os.SEEK_SET)
            listener_sha256 = hashlib.sha256(policy._read_bytes(executable, identity.MAX_EXECUTABLE_BYTES)).hexdigest()
            account.require_account_baseline(role.uid, [] if preparing else [process],
                                             expected_context=context, probe=probe)
            for check in checks:
                check()
            if (_host_context(cfg) != context or probe.process(peer.pid) != process
                    or _command(peer.pid) != argv or launch._service_binding(
                        role, plan.unit_text, process, preparing=preparing) != invocation):
                raise FleetUnavailable("service start changed while observing")
            _process_context(process, cfg, role, preparing=preparing, starting=True)
            _held(probe, fd, descriptor, peer.pid)
            observed = StartObservation(configured, pin, role, cfg, plan.unit_text, invocation, context,
                                        process, listener, listener_sha256)
            return observed, fd, descriptor
    except BaseException:
        probe.close_pidfd(fd)
        raise


class ListenerRecord:
    """One original launcher pidfd, held through the expected Listener exec and lifetime."""

    def __init__(self, observed: StartObservation, fd: int, descriptor: tuple[int, int]) -> None:
        self.observed = observed
        self.pidfd = fd
        self.descriptor = descriptor
        self._probe = identity.LinuxIdentityProbe()
        self._closed = False

    def is_alive(self) -> bool:
        """Report original lifetime liveness, raising on unavailable evidence."""
        if self._closed or self._probe.pidfd_identity(self.pidfd) != self.descriptor:
            raise FleetUnavailable("Listener record descriptor unavailable")
        alive = self._probe.pidfd_alive(self.pidfd)
        if type(alive) is not bool:
            raise FleetUnavailable("Listener liveness is unknown")
        if not alive:
            return False
        if self._probe.pidfd_pid(self.pidfd) != self.observed.process.pid:
            raise FleetUnavailable("Listener record PID changed")
        return True

    def baseline(self) -> identity.ProcessIdentity:
        """Authenticate the prepared process after its exact Listener exec."""
        if not self.is_alive():
            raise FleetUnavailable("prepared Listener exited")
        row = self.observed
        expected = replace(row.process, executable=row.listener)
        if self._probe.process(expected.pid) != expected:
            raise FleetUnavailable("prepared process has not become the exact Listener")
        if (_host_context(row.config) != row.context
                or launch._service_binding(row.role, row.unit_text, expected) != row.invocation_id
                or self._probe.worker_digest(expected.pid, expected.executable) != row.listener_sha256):
            raise FleetUnavailable("Listener boot/invocation/executable changed")
        _process_context(expected, row.config, row.role, preparing=False, starting=False)
        if self._probe.process(expected.pid) != expected or not self.is_alive():
            raise FleetUnavailable("Listener changed during baseline authentication")
        return expected

    def close(self) -> None:
        """Close this owned descriptor once; never stop a process or retry a close."""
        if not self._closed:
            self._closed = True  # An ambiguous close must not be retried on a reused FD number.
            self._probe.close_pidfd(self.pidfd)


class ListenerRegistry:
    """Root configuration plus memory-only start history; no adoption/reload API.

    The coordinator serializes calls. Closing this registry does not release
    Worker leases, prove resource cleanup, stop a Listener or clear drain.
    """

    def __init__(self, policies: Mapping[str, launch.FilePin], *,
                 daemon_policies: Mapping[str, private.PrivatePolicy] | None = None) -> None:
        self._policies = MappingProxyType(dict(policies))
        if not self._policies or len(self._policies) > 16:
            raise FleetUnavailable("bounded Listener policy registry required")
        for name, pin in self._policies.items():
            if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9-]{0,63}", name):
                raise FleetUnavailable("invalid Listener policy role")
            launch._pin({"path": pin.path, "sha256": pin.sha256})
        # Absent maps support provenance diagnostics, never require/require_idle.
        self._daemons = None if daemon_policies is None else MappingProxyType(
            _daemon_map(daemon_policies, set(self._policies)))
        self._prepared: dict[str, StartObservation] = {}
        self._listeners: dict[str, ListenerRecord] = {}
        self._closed = False

    def _pin(self, role: identity.RoleIdentity) -> launch.FilePin:
        identity._validate_role(role)
        if self._closed or role.name not in self._policies:
            raise FleetUnavailable("missing or closed Listener provenance policy")
        return self._policies[role.name]

    def prepare(self, peer: Peer, role: identity.RoleIdentity) -> None:
        """Record a new root-prepared invocation after account reconciliation."""
        pin = self._pin(role)
        previous = self._listeners.get(role.name)
        if previous is not None and previous.is_alive():
            raise FleetBusy("original Listener lifetime still held")
        observed, fd, _descriptor = _observe(peer, role, pin, preparing=True)
        try:
            old = self._prepared.get(role.name)
            if old is not None and (old.context[0], old.invocation_id) == (observed.context[0], observed.invocation_id):
                raise FleetUnavailable("duplicate service preparation cannot replace its history")
            if previous is not None:
                previous.close()
                del self._listeners[role.name]
            self._prepared[role.name] = observed
        finally:
            identity.LinuxIdentityProbe().close_pidfd(fd)

    def register(self, peer: Peer, role: identity.RoleIdentity) -> None:
        """Retain the original launcher lifetime only for its prior preparation."""
        pin = self._pin(role)
        prepared = self._prepared.get(role.name)
        if prepared is None or role.name in self._listeners:
            raise FleetUnavailable("root preparation missing or launch already recorded")
        observed, fd, descriptor = _observe(peer, role, pin, preparing=False)
        try:
            if replace(observed, process=prepared.process) != prepared:
                raise FleetUnavailable("launcher is not the root-prepared policy/invocation")
            record = ListenerRecord(observed, fd, descriptor)
            self._listeners[role.name] = record
        except BaseException:
            identity.LinuxIdentityProbe().close_pidfd(fd)
            raise

    def baseline(self, role: identity.RoleIdentity) -> identity.ProcessIdentity:
        """Require retained history for this complete configured role identity."""
        self._pin(role)
        if role.name not in self._listeners:
            raise FleetUnavailable("Listener has no retained protected-launch provenance")
        record = self._listeners[role.name]
        if record.observed.configured != role:
            raise FleetUnavailable("Listener belongs to a different configured role")
        return record.baseline()

    def require(self, role: identity.RoleIdentity, worker: AdmissionLifetime) -> None:
        """Reconcile the whole role account against the original pre-main pair."""
        with self._account_context(role) as source:
            baseline = source.baseline
            if baseline is None:
                raise FleetUnavailable("Worker has no original live prepared Listener")
            chain = worker.admission_processes()
            if (type(chain) is not tuple or len(chain) != 2 or chain[-1] != baseline
                    or chain[0].pid != worker.pid or chain[0].ppid != baseline.pid):
                raise FleetUnavailable("Worker is not the direct child of the prepared Listener")
            _reconcile_private(role, source, chain)
            if worker.admission_processes() != chain or self.baseline(role) != baseline:
                raise FleetUnavailable("original admission chain changed during account reconciliation")

    def require_idle(self, role: identity.RoleIdentity) -> None:
        """Permit only a retained live Listener, otherwise require the account empty."""
        with self._account_context(role) as source:
            expected = () if source.baseline is None else (source.baseline,)
            _reconcile_private(role, source, expected)

    def require_stopped(self, role: identity.RoleIdentity) -> None:
        """Maintenance requires no live Listener and an empty role account.

        Preserve retained history; this neither stops a service nor proves its
        system-manager transition state, which maintenance checks separately.
        """
        with self._account_context(role) as source:
            if source.baseline is not None:
                raise FleetBusy("maintenance requires the original Listener to exit")
            _reconcile_private(role, source, ())

    @contextmanager
    def _account_context(self, role: identity.RoleIdentity) -> Iterator[_AccountContext]:
        """Borrow original history while retaining the current pinned source profile.

        No current census can create a Listener record. Missing/dead history
        permits only an empty account, not adoption of a newly discovered PID.
        The coordinator serializes registry mutation and owns its lifetime.
        """
        if os.geteuid() != 0:
            raise FleetUnavailable("native account integration requires the root broker")
        pin = self._pin(role)
        if self._daemons is None or role.name not in self._daemons:
            raise FleetUnavailable("protected role requires an explicit private daemon policy")
        daemon_map, launch_map = self._daemons, self._policies
        daemon = daemon_map[role.name]
        record = self._listeners.get(role.name)
        with launch._prepared(Path(pin.path), pin.sha256) as (plan, cfg, _executable, _root, checks):
            actual = plan.role
            if ((role.name, role.uid, role.unit, role.cgroup, role.worker_executable) !=
                    (actual.name, actual.uid, actual.unit, actual.cgroup,
                     f"{actual.install_root}/bin/Runner.Worker")):
                raise FleetUnavailable("protected source does not match configured account role")
            context = _host_context(cfg)
            _bind_daemon(daemon, cfg, actual, context)
            if record is not None:
                row = record.observed
                if (row.configured != role or row.pin != pin or row.role != actual
                        or row.config != cfg or row.unit_text != plan.unit_text or row.context != context):
                    raise FleetUnavailable("current source/context differs from retained preparation")

            def original() -> identity.ProcessIdentity | None:
                if self._closed or self._listeners.get(role.name) is not record:
                    raise FleetUnavailable("original account provenance record changed")
                return record.baseline() if record is not None and record.is_alive() else None

            baseline = original()
            def current() -> None:
                if (self._daemons is not daemon_map or self._policies is not launch_map
                        or self._pin(role) != pin
                        or _host_context(cfg) != context or original() != baseline):
                    raise FleetUnavailable("original daemon policy/source/account context changed")
                _bind_daemon(daemon, cfg, actual, context)
            for check in checks:
                check()
            current()
            yield _AccountContext(context, baseline, daemon, current)
            # _prepared holds policy/helper/Listener paths; repeat the complete
            # immutable runtime scan as well, not just those selected files.
            launch.runtime.inspect_runtime_layout(Path(cfg.runtime_policy.path),
                expected_sha256=cfg.runtime_policy.sha256, archive_path=Path(cfg.archive_path))
            for check in checks:
                check()
            current()

    def close(self) -> None:
        """Discard history and close owned handles without claiming workload cleanup."""
        if self._closed:
            return
        self._closed = True
        errors = []
        for record in self._listeners.values():
            try:
                record.close()
            except OSError as exc:
                errors.append(exc)
        self._prepared.clear()
        self._listeners.clear()
        if errors:
            raise FleetUnavailable("Listener descriptor cleanup unavailable") from errors[0]
