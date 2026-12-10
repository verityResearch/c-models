#!/usr/bin/env python3
"""Concrete default-Docker exclusion, bound to the coordinator's private roles.

No enrollment, endpoint fallback, API writes or installation. The remaining
tracked-work/source/runtime/refresh and native acceptance gates still apply.
"""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
import os
from pathlib import PurePosixPath
import re
import sys

import swan_fleet_account_census as account
import swan_fleet_activated_docker as activated
import swan_fleet_cgroups as cgroups
import swan_fleet_docker as docker
from swan_fleet_gate import FleetBusy, FleetUnavailable
from swan_fleet_identity import RoleIdentity
import swan_fleet_service as service
from swan_fleet_subtree import _context as context_policy


@dataclass(frozen=True)
class DirectDefaultPolicy:
    """Explicit direct-peer default endpoint plus reviewed host context."""

    docker: docker.DockerPolicy
    host_context: account.Context
    cgroup_namespace: tuple[int, int]


DefaultPolicy = DirectDefaultPolicy | activated.ActivatedPolicy


def _policy(profile: DefaultPolicy) -> None:
    if type(profile) is activated.ActivatedPolicy:
        activated._policy(profile)
    elif type(profile) is DirectDefaultPolicy:
        docker._policy(profile.docker)
        context_policy(profile.host_context, profile.cgroup_namespace)
        if profile.docker.boot_id != profile.host_context[0]:
            raise FleetUnavailable("default daemon boot differs from reviewed host")
    else:
        raise FleetUnavailable("explicit direct or activated default profile required")


def _bindings(profile: DefaultPolicy, registry: service.ListenerRegistry,
              roles: tuple[RoleIdentity, ...]) -> tuple[object, object]:
    if (type(registry) is not service.ListenerRegistry or registry._closed
            or registry._daemons is None or type(roles) is not tuple or not roles
            or len(roles) > 16 or any(type(role) is not RoleIdentity for role in roles)
            or len({role.name for role in roles}) != len(roles)
            or len({role.uid for role in roles}) != len(roles)
            or {role.name for role in roles} != set(registry._policies)
            or set(registry._daemons) != set(registry._policies)):
        raise FleetUnavailable("default daemon requires the exact retained private role registry")
    service._daemon_map(registry._daemons, set(registry._policies))
    selected = profile.docker
    for role in roles:
        registry._pin(role)
        private = registry._daemons[role.name]
        if (private.host_context != profile.host_context
                or private.cgroup_namespace != profile.cgroup_namespace
                or str(PurePosixPath(role.cgroup).parent) != private.cgroup_parent
                or selected.unit in {private.docker.unit, role.unit}
                or selected.engine_id == private.docker.engine_id
                or selected.socket_gid == private.docker.socket_gid
                or service._overlap(selected.cgroup, private.cgroup_parent)
                or any(service._overlap(path, owned) for path in
                       (selected.socket, selected.data_root) for owned in service._daemon_paths(private))):
            raise FleetUnavailable("default daemon aliases a private role or differs from its host context")
    return registry._policies, registry._daemons


def _host_context(profile: DefaultPolicy, proc: int, mount: int) -> None:
    if (os.getresuid() != (0, 0, 0) or os.getresgid() != (0, 0, 0)
            or account._validate_proc(proc) != profile.host_context
            or cgroups._mount_id(proc) != mount
            or cgroups._context() != (*profile.host_context[:2], profile.cgroup_namespace)):
        raise FleetUnavailable("default daemon requires the reviewed root host procfs context")
    for name, expected in (("mnt", profile.host_context[1]), ("pid", profile.host_context[2]),
                           ("cgroup", profile.cgroup_namespace)):
        if service._namespace(1, name) != expected:
            raise FleetUnavailable("default daemon context differs from PID1 namespaces")
    if service.launch._namespace("user") != service._namespace(1, "user"):
        raise FleetUnavailable("default daemon observer is outside the host user namespace")


class DefaultDaemonGuard:
    """Fresh mandatory predicate; the caller supplies its actual registry/roles."""

    def __init__(self, profile: DefaultPolicy):
        _policy(profile)
        self.profile = profile

    def require_idle(self, registry: service.ListenerRegistry,
                     roles: tuple[RoleIdentity, ...]) -> None:
        """Deny foreign containers or unknown evidence without touching workloads."""
        if sys.platform != "linux":
            raise FleetUnavailable("default daemon integration requires Linux")
        profile = self.profile
        _policy(profile)
        original = _bindings(profile, registry, roles)
        budget = account._Budget()
        try:
            with ExitStack() as stack:
                proc = os.open(account._PROC, account._FLAGS | os.O_DIRECTORY)
                stack.callback(os.close, proc)
                mount = cgroups._mount_id(proc)
                def current() -> None:
                    budget.check()
                    _host_context(profile, proc, mount)
                    latest = _bindings(profile, registry, roles)
                    if self.profile is not profile or any(a is not b for a, b in zip(original, latest)):
                        raise FleetUnavailable("original default policy or private registry changed")
                current()
                if type(profile) is DirectDefaultPolicy:
                    observed = docker.observe_daemon(profile.docker)
                elif type(profile) is activated.ActivatedPolicy:
                    result = activated.observe_activated_daemon(profile)
                    if type(result) is not activated.ActivatedObservation:
                        raise FleetUnavailable("unexpected activated default observation")
                    observed = result.docker
                else:
                    raise FleetUnavailable("default observation profile changed")
                current()
                if (type(observed) is not docker.DockerObservation
                        or type(observed.containers) is not tuple
                        or observed.engine_id != profile.docker.engine_id
                        or observed.engine_version != profile.docker.engine_version
                        or observed.image_id != docker.APPROVED_IMAGE or observed.api_version != docker.API_VERSION
                        or type(observed.pid) is not int or observed.pid <= 1
                        or type(observed.starttime) is not int or observed.starttime <= 0
                        or type(observed.invocation_id) is not str
                        or re.fullmatch(r"[0-9a-f]{32}", observed.invocation_id) is None
                        or observed.invocation_id == "0" * 32):
                    raise FleetUnavailable("unexpected default daemon observation")
                if observed.containers:
                    raise FleetBusy("default daemon retains all-state container residue")
            budget.check()
        except (OSError, ValueError, TypeError, RecursionError) as exc:
            raise FleetUnavailable("default daemon observation unavailable") from exc
