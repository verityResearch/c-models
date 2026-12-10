#!/usr/bin/env python3
"""Complete broker policy codec and pinned read-only snapshot, not a bootstrap."""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any

import swan_fleet_assembly as assembly
from swan_fleet_gate import FleetUnavailable
import swan_fleet_policy as protected

POLICY_PATH = "/etc/c-models-fleet/broker.json"
MAX_POLICY_BYTES = 512 * 1024
MAX_POLICY_DEPTH = 24
MAX_POLICY_NODES = 32768
MAX_SEQUENCE = 4096
MAX_STRING_BYTES = 4096

_NS = (int, int)
_CONTEXT = (str, _NS, _NS)
_DEFAULT = object()

# Closed version1 schemas. Lists mean bounded sequences -> immutable tuples;
# tuples mean exact positional arity. Input never selects a Python class/import.
_SCHEMAS: dict[Any, dict[str, Any]] = {
    assembly.identity.RoleIdentity: {
        "name": str, "uid": int, "unit": str, "cgroup": str,
        "worker_executable": str, "worker_sha256": str,
    },
    assembly.launch.FilePin: {"path": str, "sha256": str},
    assembly.resources.Budget: {
        "name": str, "cgroup": str, "cpus": [int], "quota_us": int,
        "period_us": int, "memory_bytes": int, "swap_bytes": int, "pids": int,
    },
    assembly.resources.ResourcePolicy: {
        "context": _CONTEXT, "online_cpus": [int], "siblings": [[int]],
        "memory_bytes": int, "reserve_bytes": int, "control": assembly.resources.Budget,
        "aggregate": assembly.resources.Budget, "roles": [assembly.resources.Budget],
    },
    assembly.work_module.selection.InputPin: {"path": str, "size": int, "sha256": str},
    assembly.work_module.selection.WorkCommand: {
        "argv": [str], "executable_sha256": str, "source_files": [str],
        "inputs": [assembly.work_module.selection.InputPin], "outputs": [str],
    },
    assembly.work_module.selection.SelectionPolicy: {
        "repo_root": str, "source_commit": str, "mainline_commit": str,
        "source_owner_uid": int, "git_sha256": str, "commands": [assembly.work_module.selection.WorkCommand],
    },
    assembly.work_module.WorkPolicy: {
        "uid": int, "gid": int, "scope": str, "working_directory": str,
        "host_context": _CONTEXT, "cgroup_namespace": _NS,
        "systemd_run_sha256": str, "systemctl_sha256": str, "busctl_sha256": str,
        "selection": assembly.work_module.selection.SelectionPolicy,
    },
    assembly.activity.HostActivityPolicy: {
        "host_context": _CONTEXT, "cgroup_namespace": _NS, "busctl_sha256": str,
        "nvidia_smi_sha256": str, "driver_version": str, "gpu_uuids": [str],
    },
    assembly.private.DockerPolicy: {
        "socket": str, "socket_gid": int, "unit": str, "cgroup": str,
        "executable": str, "executable_sha256": str, "boot_id": str,
        "engine_id": str, "engine_version": str, "data_root": str,
    },
    assembly.private.PrivatePolicy: {
        "docker": assembly.private.DockerPolicy, "host_context": _CONTEXT,
        "config": str, "config_sha256": str, "exec_root": str, "pidfile": str,
        "cgroup_parent": str, "labels": [str], "containerd_executable": str,
        "containerd_sha256": str, "containerd_config_sha256": str,
        "cgroup_namespace": _NS, "libnetwork_socket": str,
    },
    assembly.default_daemon.DirectDefaultPolicy: {
        "docker": assembly.private.DockerPolicy, "host_context": _CONTEXT,
        "cgroup_namespace": _NS,
    },
    assembly.default_daemon.activated.ActivatedPolicy: {
        "docker": assembly.private.DockerPolicy, "socket_unit": str,
        "host_context": _CONTEXT, "cgroup_namespace": _NS,
        "manager_executable": str, "manager_sha256": str, "manager_cgroup": str,
        "libnetwork_socket": str,
    },
    assembly.labels_module.RunnerBinding: {
        "runner_id": int, "name": str, "role": str, "kind": str, "base_labels": [str],
    },
    assembly.labels_module.LabelPolicy: {
        "host": str, "runners": [assembly.labels_module.RunnerBinding],
    },
    assembly.AssemblyPolicy: {
        "state_root": str, "roles": [assembly.identity.RoleIdentity],
        "listener_pins": [(str, assembly.launch.FilePin)],
        "private_daemons": [(str, assembly.private.PrivatePolicy)],
        "resources": assembly.resources.ResourcePolicy, "work": assembly.work_module.WorkPolicy,
        "foreign": assembly.activity.HostActivityPolicy, "default": _DEFAULT,
        "labels": assembly.labels_module.LabelPolicy, "operator_config": str, "gh_sha256": str,
    },
}


def _bounds(value: Any) -> None:
    pending = [(value, 0)]
    nodes = 0
    while pending:
        item, depth = pending.pop()
        nodes += 1
        if nodes > MAX_POLICY_NODES or depth > MAX_POLICY_DEPTH:
            raise ValueError("policy shape bound exceeded")
        if type(item) is str:
            if (len(item.encode("utf-8", "strict")) > MAX_STRING_BYTES
                    or any(ord(char) < 32 or ord(char) == 127 for char in item)):
                raise ValueError("invalid policy string")
        elif type(item) is int:
            if not -(2**63) <= item < 2**63:
                raise ValueError("policy integer bound exceeded")
        elif type(item) is list:
            if len(item) > MAX_SEQUENCE:
                raise ValueError("policy sequence bound exceeded")
            pending.extend((child, depth + 1) for child in item)
        elif type(item) is dict:
            if len(item) > MAX_SEQUENCE:
                raise ValueError("policy object bound exceeded")
            pending.extend((child, depth + 1) for pair in item.items() for child in pair)
        else:
            raise ValueError("unsupported policy scalar")


def _typed(value: Any, schema: Any) -> Any:
    if schema is str or schema is int:
        if type(value) is not schema:
            raise ValueError("wrong scalar type")
        return value
    if type(schema) is list:
        if type(value) is not list:
            raise ValueError("sequence required")
        return tuple(_typed(item, schema[0]) for item in value)
    if type(schema) is tuple:
        if type(value) is not list or len(value) != len(schema):
            raise ValueError("positional shape differs")
        return tuple(_typed(item, shape) for item, shape in zip(value, schema, strict=True))
    if schema is _DEFAULT:
        protected._keys(value, {"kind", "policy"})
        choices = {"direct": assembly.default_daemon.DirectDefaultPolicy,
                   "activated": assembly.default_daemon.activated.ActivatedPolicy}
        if type(value["kind"]) is not str or value["kind"] not in choices:
            raise ValueError("explicit default daemon mode required")
        return _typed(value["policy"], choices[value["kind"]])
    fields = _SCHEMAS[schema]
    protected._keys(value, set(fields))
    return schema(**{key: _typed(value[key], shape) for key, shape in fields.items()})


def decode_policy(raw: bytes) -> assembly.AssemblyPolicy:
    """Decode exact version1 bytes; return no owner, host observation or authority."""
    try:
        if type(raw) is not bytes or not 0 < len(raw) <= MAX_POLICY_BYTES:
            raise ValueError("policy bytes unavailable or oversized")
        value = json.loads(raw.decode("utf-8", "strict"), object_pairs_hook=protected._object,
            parse_float=protected._reject_number, parse_constant=protected._reject_number)
        _bounds(value)
        protected._keys(value, {"schema_version", "assembly"})
        if type(value["schema_version"]) is not int or value["schema_version"] != 1:
            raise ValueError("unsupported broker policy version")
        policy = _typed(value["assembly"], assembly.AssemblyPolicy)
        assembly._maps(policy)  # Existing static per-component and cross-policy checks.
        return policy
    except (ValueError, TypeError, KeyError, RecursionError, FleetUnavailable):
        raise FleetUnavailable("broker policy unavailable; review pinned configuration") from None


def load_policy(expected_sha256: str) -> assembly.AssemblyPolicy:
    """Read one protected fixed-file snapshot under an independent reviewed pin."""
    try:
        assembly._root()
        if type(expected_sha256) is not str or not protected._sha(expected_sha256):
            raise ValueError("independent policy pin required")
        with protected._anchored(POLICY_PATH, "file") as fd:
            if not 0 < os.fstat(fd).st_size <= MAX_POLICY_BYTES:
                raise ValueError("policy file size outside bound")
            raw = protected._read_bytes(fd, MAX_POLICY_BYTES)
            if hashlib.sha256(raw).hexdigest() != expected_sha256:
                raise ValueError("policy pin mismatch")
            policy = decode_policy(raw)
        # A return inside the context would obscure that final rebinding gates it.
        assembly._root()
        return policy
    except (OSError, ValueError, TypeError, RecursionError, FleetUnavailable):
        raise FleetUnavailable("broker policy unavailable; review pinned configuration") from None
