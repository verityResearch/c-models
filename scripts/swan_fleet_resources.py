#!/usr/bin/env python3
"""Read-only actual resource binding for full fleet Readiness; never admission.

Policy/context must come from protected root configuration, not current client
observations. No installer, cgroup writes, task migration or numeric defaults.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import os
from pathlib import PurePosixPath
import re
import sys
import uuid

import swan_fleet_cgroups as groups
from swan_fleet_gate import FleetUnavailable
from swan_fleet_identity import RoleIdentity, _validate_role

Context = tuple[str, tuple[int, int], tuple[int, int]]
_CPU_ROOT = "/sys/devices/system/cpu"
_MAX_CPUS = 4096
_LIMIT = 32768
_FILES = ("memory.max", "memory.swap.max", "pids.max", "cpu.max", "cpu.max.burst", "cpuset.cpus.effective")


@dataclass(frozen=True)
class Budget:
    """Explicit expected limits on one non-root cgroup and its descendants."""

    name: str
    cgroup: str
    cpus: tuple[int, ...]
    quota_us: int
    period_us: int
    memory_bytes: int
    swap_bytes: int
    pids: int


@dataclass(frozen=True)
class ResourcePolicy:
    """Root-supplied capacity and topology, not a self-enrolling current snapshot."""

    context: Context
    online_cpus: tuple[int, ...]
    siblings: tuple[tuple[int, ...], ...]
    memory_bytes: int
    reserve_bytes: int
    control: Budget
    aggregate: Budget
    roles: tuple[Budget, ...]


@dataclass(frozen=True)
class HostResources:
    """Observed online sibling topology and MemTotal; not free memory or a lease."""

    online_cpus: tuple[int, ...]
    siblings: tuple[tuple[int, ...], ...]
    memory_bytes: int


@dataclass(frozen=True)
class ResourceObservation:
    """Two matching kernel observations of the declared limits and scope identities."""

    host: HostResources
    budgets: tuple[Budget, ...]
    scopes: tuple[tuple[str, groups.ScopeIdentity], ...]
    authority: str = field(default="resource_observation_not_readiness", init=False)


def _integer(value: object, minimum: int = 1, maximum: int = 2**63 - 1) -> bool:
    return type(value) is int and minimum <= value <= maximum


def _cpu_tuple(value: object) -> bool:
    return (type(value) is tuple and 0 < len(value) <= _MAX_CPUS
            and all(_integer(item, 0, _MAX_CPUS - 1) for item in value)
            and tuple(sorted(set(value))) == value)


def _cpulist(raw: bytes) -> tuple[int, ...]:
    if not 0 < len(raw) <= _LIMIT or not raw.endswith(b"\n"):
        raise FleetUnavailable("CPU list is missing or unbounded")
    result = []
    for term in raw[:-1].split(b","):
        match = re.fullmatch(rb"(0|[1-9][0-9]{0,3})(?:-(0|[1-9][0-9]{0,3}))?", term)
        if match is None:
            raise FleetUnavailable("malformed CPU list")
        first, last = int(match[1]), int(match[2] or match[1])
        if not 0 <= first <= last < _MAX_CPUS or len(result) + last - first + 1 > _MAX_CPUS:
            raise FleetUnavailable("CPU list exceeds bounds")
        result.extend(range(first, last + 1))
    cpus = tuple(result)
    if not _cpu_tuple(cpus):
        raise FleetUnavailable("CPU list is duplicated or out of order")
    return cpus


def _topology(online: tuple[int, ...], siblings: tuple[tuple[int, ...], ...]) -> None:
    if (not _cpu_tuple(online) or type(siblings) is not tuple or not siblings
            or len(siblings) > _MAX_CPUS or not all(_cpu_tuple(group) for group in siblings)
            or tuple(sorted(siblings)) != siblings
            or tuple(sorted(cpu for group in siblings for cpu in group)) != online):
        raise FleetUnavailable("incomplete or ambiguous CPU sibling topology")


def host_resources() -> HostResources:
    """Read bounded native topology and memory; callers separately bind host context."""
    if sys.platform != "linux":
        raise FleetUnavailable("resource topology requires Linux")
    try:
        online = _cpulist(groups._read_path(f"{_CPU_ROOT}/online", _LIMIT))
        rows = {cpu: _cpulist(groups._read_path(
            f"{_CPU_ROOT}/cpu{cpu}/topology/core_cpus_list", _LIMIT)) for cpu in online}
        if any(cpu not in sibling or any(rows.get(other) != sibling for other in sibling)
               for cpu, sibling in rows.items()):
            raise FleetUnavailable("CPU sibling topology is not reciprocal and online")
        siblings = tuple(sorted(set(rows.values())))
        _topology(online, siblings)
        memory = [re.fullmatch(rb"MemTotal:[ \t]+([1-9][0-9]*) kB", line)
                  for line in groups._read_path("/proc/meminfo", _LIMIT).splitlines()
                  if line.startswith(b"MemTotal:")]
        if len(memory) != 1 or memory[0] is None or not _integer(int(memory[0][1]) * 1024):
            raise FleetUnavailable("native physical memory is unavailable")
        return HostResources(online, siblings, int(memory[0][1]) * 1024)
    except (OSError, ValueError) as exc:
        raise FleetUnavailable("native host resource observation unavailable") from exc


def _budget(budget: Budget) -> None:
    if (type(budget) is not Budget or not isinstance(budget.name, str)
            or re.fullmatch(r"[a-z][a-z0-9-]{0,63}", budget.name) is None
            or not isinstance(budget.cgroup, str) or len(budget.cgroup) > 4096
            or re.fullmatch(r"(?:/[A-Za-z0-9_@:-][A-Za-z0-9_.@:-]*){1,32}", budget.cgroup) is None
            or any(part in {".", ".."} for part in budget.cgroup.split("/"))
            or not _cpu_tuple(budget.cpus)
            or not _integer(budget.quota_us, 1000) or not _integer(budget.period_us, 1000, 1000000)
            or not _integer(budget.memory_bytes) or not _integer(budget.swap_bytes, 0)
            or not _integer(budget.pids) or budget.quota_us > budget.period_us * len(budget.cpus)):
        raise FleetUnavailable("invalid explicit resource budget")


def _policy(policy: ResourcePolicy) -> tuple[Budget, ...]:
    if (type(policy) is not ResourcePolicy or type(policy.roles) is not tuple
            or not 1 <= len(policy.roles) <= 16 or type(policy.context) is not tuple
            or len(policy.context) != 3 or not isinstance(policy.context[0], str)
            or any(type(pair) is not tuple or len(pair) != 2
                   or not all(_integer(value) for value in pair) for pair in policy.context[1:])):
        raise FleetUnavailable("bounded root resource policy/context required")
    try:
        boot = uuid.UUID(policy.context[0])
    except ValueError as exc:
        raise FleetUnavailable("invalid resource boot context") from exc
    if str(boot) != policy.context[0] or boot.int == 0:
        raise FleetUnavailable("invalid resource boot context")
    _topology(policy.online_cpus, policy.siblings)
    budgets = (policy.control, policy.aggregate, *policy.roles)
    for budget in budgets:
        _budget(budget)
    control, aggregate = policy.control, policy.aggregate
    if (len({b.name for b in budgets}) != len(budgets) or len({b.cgroup for b in budgets}) != len(budgets)
            or PurePosixPath(control.cgroup).is_relative_to(aggregate.cgroup)
            or PurePosixPath(aggregate.cgroup).is_relative_to(control.cgroup)
            or set(control.cpus) & set(aggregate.cpus)
            or set(control.cpus) | set(aggregate.cpus) != set(policy.online_cpus)
            or any(not (set(s) <= set(control.cpus) or set(s) <= set(aggregate.cpus)) for s in policy.siblings)
            or any(PurePosixPath(b.cgroup).parent != PurePosixPath(aggregate.cgroup)
                   or not set(b.cpus) <= set(aggregate.cpus) for b in policy.roles)):
        raise FleetUnavailable("resource hierarchy or reserved control CPU boundary rejected")
    if (not _integer(policy.memory_bytes) or not _integer(policy.reserve_bytes)
            or aggregate.memory_bytes + control.memory_bytes + policy.reserve_bytes > policy.memory_bytes
            or sum(b.memory_bytes for b in policy.roles) > aggregate.memory_bytes
            or sum(b.pids for b in policy.roles) > aggregate.pids
            or sum(Fraction(b.quota_us, b.period_us) for b in policy.roles)
               > Fraction(aggregate.quota_us, aggregate.period_us)
            or any(b.swap_bytes != 0 for b in (aggregate, *policy.roles))):
        raise FleetUnavailable("resource budgets exceed aggregate/host reservation or permit compute swap")
    return budgets


def _matches(budget: Budget, raw: dict[str, bytes]) -> bool:
    return (raw["memory.max"] == f"{budget.memory_bytes}\n".encode()
            and raw["memory.swap.max"] == f"{budget.swap_bytes}\n".encode()
            and raw["pids.max"] == f"{budget.pids}\n".encode()
            and raw["cpu.max"] == f"{budget.quota_us} {budget.period_us}\n".encode()
            and raw["cpu.max.burst"] == b"0\n"
            and _cpulist(raw["cpuset.cpus.effective"]) == budget.cpus)


class FleetResourceGuard:
    """Retain and validate all reviewed scopes; no installation, admission or cleanup."""

    def __init__(self, policy: ResourcePolicy) -> None:
        self.policy = policy
        self.budgets = _policy(policy)
        self._closed = False
        self._fds: list[int] = []
        self._scopes: list[groups.CgroupPopulationGuard] = []
        self._files: list[dict[str, tuple[int, tuple[int, int, int]]]] = []
        try:
            for budget in self.budgets:
                guard = groups.CgroupPopulationGuard(budget.cgroup)
                self._scopes.append(guard)
                parent = guard._descriptors[guard._directory_count - 1]
                files = {}
                for name in _FILES:
                    fd = os.open(name, groups._FLAGS, dir_fd=parent)
                    self._fds.append(fd)
                    files[name] = (fd, groups._stamp(groups._metadata(fd, directory=False)))
                self._files.append(files)
            self._check()
        except BaseException as exc:
            self.close()
            if isinstance(exc, (OSError, ValueError)):
                raise FleetUnavailable("cannot retain fleet resource files") from exc
            raise

    def _check(self) -> None:
        if self._closed:
            raise FleetUnavailable("resource guard is closed")
        if groups._context() != self.policy.context:
            raise FleetUnavailable("resource host context changed")
        for guard, files in zip(self._scopes, self._files, strict=True):
            guard._check()
            observed = (guard.identity.boot_id, guard.identity.mount_namespace, guard.identity.cgroup_namespace)
            if observed != self.policy.context:
                raise FleetUnavailable("resource scope is not in the root-prepared host context")
            parent = guard._descriptors[guard._directory_count - 1]
            for name, (fd, stamp) in files.items():
                if (groups._stamp(groups._metadata(fd, directory=False)) != stamp
                        or groups._stamp(os.stat(name, dir_fd=parent, follow_symlinks=False)) != stamp
                        or groups._mount_id(fd) != guard.identity.mount_id):
                    raise FleetUnavailable("retained resource file or mount changed")

    def observe(self) -> ResourceObservation:
        """Require two complete exact resource samples plus host/topology continuity."""
        try:
            self._check()
            expected = HostResources(self.policy.online_cpus, self.policy.siblings, self.policy.memory_bytes)
            if host_resources() != expected:
                raise FleetUnavailable("reviewed host topology or physical memory changed")
            for _ in range(2):
                for budget, guard, files in zip(self.budgets, self._scopes, self._files, strict=True):
                    population = guard.observe()
                    if population.first.frozen or population.last.frozen:
                        raise FleetUnavailable("resource hierarchy is frozen")
                    raw = {name: groups._read(fd, _LIMIT) for name, (fd, _) in files.items()}
                    if not _matches(budget, raw):
                        raise FleetUnavailable(f"actual resource limits differ for {budget.name}")
                self._check()
            if host_resources() != expected:
                raise FleetUnavailable("host resources changed during observation")
            self._check()
            return ResourceObservation(expected, self.budgets,
                tuple((b.name, g.identity) for b, g in zip(self.budgets, self._scopes, strict=True)))
        except (OSError, ValueError) as exc:
            raise FleetUnavailable("fleet resource observation unavailable") from exc

    def require(self) -> None:
        """Validate resources only; every other Readiness predicate remains mandatory."""
        self.observe()

    def require_roles(self, roles: tuple[RoleIdentity, ...]) -> None:
        """Bind the complete configured compute fleet, then recheck actual resources.

        Declared service placement is not proof that live tasks/containers are
        there. The caller still owes authenticated placement and full Readiness.
        """
        if (type(roles) is not tuple or len(roles) != len(self.policy.roles)
                or any(type(role) is not RoleIdentity for role in roles)
                or _policy(self.policy) != self.budgets):
            raise FleetUnavailable("resource guard requires the exact configured role tuple")
        for role in roles:
            _validate_role(role)
        budgets = {budget.name: budget for budget in self.policy.roles}
        if (len({role.name for role in roles}) != len(roles)
                or {role.name for role in roles} != set(budgets)
                or any(role.cgroup == budgets[role.name].cgroup
                       or not PurePosixPath(role.cgroup).is_relative_to(budgets[role.name].cgroup)
                       for role in roles)):
            raise FleetUnavailable("configured role escapes or omits its resource budget")
        self.require()

    def close(self) -> None:
        """Close owned descriptors once without modifying any kernel resource state."""
        if self._closed:
            return
        self._closed = True
        errors = []
        for fd in reversed(self._fds):
            try:
                os.close(fd)
            except OSError as exc:
                errors.append(exc)
        for guard in reversed(self._scopes):
            try:
                guard.close()
            except FleetUnavailable as exc:
                errors.append(exc)
        if errors:
            raise FleetUnavailable("resource descriptor cleanup unavailable") from errors[0]

    def __enter__(self) -> FleetResourceGuard:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
