#!/usr/bin/env python3
"""Tracked system-manager work backend; no installer or executing CLI.

Only the root coordinator's reserved work path may call launch. Provisioning,
operator label transactions and native acceptance remain separate requirements.
"""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
import json
import os
from pathlib import PurePosixPath
import pwd
import re
import sys
from typing import Protocol

import swan_fleet_account_census as account
import swan_fleet_cgroups as groups
import swan_fleet_host_activity as queries
from swan_fleet_coordinator import FleetCoordinator, Lifetime, _unique_object
from swan_fleet_gate import FleetBusy, FleetUnavailable
import swan_fleet_identity as identity
import swan_fleet_policy as protected
import swan_fleet_resources as resources
import swan_fleet_service as service
import swan_fleet_subtree as subtree
import swan_fleet_work_selection as selection


UNIT = "c-models-work.service"
UNIT_PATH = "/org/freedesktop/systemd1/unit/c_2dmodels_2dwork_2eservice"
_TOOLS = {"run":"/usr/bin/systemd-run", "ctl":"/usr/bin/systemctl", "bus":"/usr/bin/busctl"}
_STATIC = {"Type":"exec", "ExitType":"cgroup", "RemainAfterExit":"yes", "Restart":"no",
    "NoNewPrivileges":"yes", "ProtectControlGroups":"yes", "Delegate":"no", "KillMode":"control-group",
    "StandardInput":"null", "StandardOutput":"journal", "StandardError":"journal", "UMask":"0077",
    "DynamicUser":"no", "ProtectSystem":"strict", "ProtectHome":"read-only"}
_EMPTY = ("DropInPaths", "SupplementaryGroups", "CapabilityBoundingSet", "AmbientCapabilities",
          "PassEnvironment", "PAMName")
_TYPED_EMPTY = {**dict.fromkeys(("ExecConditionEx", "ExecStartPreEx", "ExecStartPostEx", "ExecStopEx",
                               "ExecStopPostEx", "ExecReloadEx"), "a(sasasttttuii)"),
                "EnvironmentFiles":"a(sb)"}
_FIELDS = {*_STATIC, *_EMPTY, "Id", "LoadState", "ActiveState", "SubState", "InvocationID", "Job",
    "NeedDaemonReload", "Transient", "ControlGroup", "Slice", "User", "Group", "WorkingDirectory",
    "MainPID", "ExecMainPID", "ExecMainCode", "ExecMainStatus", "Environment", "FragmentPath",
    "ExecMainStartTimestampMonotonic", "ExecMainExitTimestampMonotonic", "ReadOnlyPaths", "ReadWritePaths"}
_ENV = ("PATH=/usr/bin:/bin", "LANG=C.UTF-8", "LC_ALL=C.UTF-8")


@dataclass(frozen=True)
class WorkPolicy:
    """Reviewed account/scope/tool policy, not current-state auto-enrollment."""

    uid: int
    gid: int
    scope: str
    working_directory: str
    host_context: account.Context
    cgroup_namespace: tuple[int, int]
    systemd_run_sha256: str
    systemctl_sha256: str
    busctl_sha256: str
    selection: selection.SelectionPolicy


def _policy(p: WorkPolicy) -> None:
    if type(p) is not WorkPolicy:
        raise FleetUnavailable("explicit work policy required")
    subtree._context(p.host_context, p.cgroup_namespace)
    selection.validate_policy(p.selection)
    if p.selection.repo_root != p.working_directory or p.selection.source_owner_uid == p.uid:
        raise FleetUnavailable("work selection differs from source/account policy")
    for path in (p.scope, p.working_directory):
        protected._canonical(path, absolute=True)
        if re.fullmatch(r"/[A-Za-z0-9_./-]+", path) is None:
            raise FleetUnavailable("work policy paths cannot contain unit specifiers")
    if (any(type(number) is not int or not 0 < number < 2**32 - 1 for number in (p.uid, p.gid))
            or not p.scope.endswith("-work.slice")
            or any(type(pin) is not str or re.fullmatch(r"[0-9a-f]{64}", pin) is None for pin in
                   (p.systemd_run_sha256, p.systemctl_sha256, p.busctl_sha256))):
        raise FleetUnavailable("invalid work account/scope/tool policy")


def _argv(args: list[str]) -> tuple[str, ...]:
    if (type(args) is not list or not 0 < len(args) <= 128
            or any(type(arg) is not str or not arg or "\0" in arg
                   or any(0xd800 <= ord(c) <= 0xdfff for c in arg) for arg in args)
            or sum(len(arg.encode()) for arg in args) > 2048):
        raise FleetUnavailable("bounded nonempty work argv required")
    protected._canonical(args[0], absolute=True)
    return tuple(args)


def launch_command(p: WorkPolicy, args: list[str]) -> tuple[str, ...]:
    """Build literal systemd argv; this function does not launch anything."""
    _policy(p)
    argv = _argv(args)
    properties = {**_STATIC, **_access_paths(p, argv), "CapabilityBoundingSet":"", "AmbientCapabilities":"",
                  "User":str(p.uid), "Group":str(p.gid),
                  "WorkingDirectory":p.working_directory}
    return (_TOOLS["run"], "--system", "--no-ask-password", "--quiet", "--unit=" + UNIT,
        "--description=c-models tracked operator work", "--service-type=exec", "--expand-environment=no",
        "--slice=" + PurePosixPath(p.scope).name,
        *("--property=" + key + "=" + value for key, value in properties.items()),
        *("--setenv=" + value for value in _ENV), "--", *argv)


def _access_paths(p: WorkPolicy, args: tuple[str, ...]) -> dict[str, str]:
    command = selection.select_command(p.selection, list(args))
    return {"ReadOnlyPaths":" ".join((p.working_directory, *(pin.path for pin in command.inputs))),
            "ReadWritePaths":" ".join(command.outputs)}


def _unit_fields(raw: bytes) -> dict[str, str]:
    if type(raw) is not bytes or not 0 < len(raw) <= 65536 or not raw.endswith(b"\n"):
        raise FleetUnavailable("missing or unbounded work unit properties")
    result = {}
    try:
        lines = raw.decode("utf-8", "strict").splitlines()
    except UnicodeError as exc:
        raise FleetUnavailable("non-UTF8 work unit properties") from exc
    for line in lines:
        key, separator, value = line.partition("=")
        if not separator or key not in _FIELDS or key in result:
            raise FleetUnavailable("malformed work unit properties")
        result[key] = value
    if set(result) != _FIELDS or result["Id"] != UNIT or result["Job"] or result["NeedDaemonReload"] != "no":
        raise FleetUnavailable("work unit identity or pending manager job unavailable")
    return result


def _missing(row: dict[str, str]) -> bool:
    if row["LoadState"] != "not-found":
        if row["LoadState"] != "loaded":
            raise FleetUnavailable("work unit load state is unknown")
        return False
    if any(row[key] != value for key, value in {"ActiveState":"inactive", "SubState":"dead",
        "InvocationID":"", "ControlGroup":"", "MainPID":"0", "ExecMainPID":"0", "Transient":"no"}.items()):
        raise FleetUnavailable("missing work unit has inconsistent state")
    return True


def _execution(raw: bytes, expected: tuple[str, ...]) -> tuple[int, int, int, int, int]:
    """Return monotonic start/exit, PID, code, status from typed ExecStartEx."""
    try:
        if type(raw) is not bytes or not 0 < len(raw) <= 65536:
            raise ValueError("unbounded execution record")
        value = json.loads(raw.decode("utf-8", "strict"), object_pairs_hook=_unique_object)
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise FleetUnavailable("malformed work execution record") from exc
    if (type(value) is not dict or set(value) != {"type", "data"}
            or value["type"] != "a(sasasttttuii)" or type(value["data"]) is not list
            or len(value["data"]) != 1):
        raise FleetUnavailable("typed single work execution required")
    row = value["data"][0]
    if (type(row) is not list or len(row) != 10 or row[0] != expected[0]
            or row[1] != list(expected) or row[2] != ["no-env-expand"]
            or any(type(v) is not int or not 0 <= v < 2**64 for v in row[3:7])
            or any(type(v) is not int or not 0 <= v < 2**31 for v in row[7:])
            or row[3] == 0 or row[4] == 0 or row[7] <= 1):
        raise FleetUnavailable("work execution differs from original literal command")
    return row[4], row[6], row[7], row[8], row[9]


def _executions(raw: bytes, expected: tuple[str, ...]) -> tuple[int, int, int, int, int]:
    """Structured empty arrays are not printed by systemctl show, even --all."""
    try:
        if type(raw) is not bytes or not 0 < len(raw) <= 65536:
            raise ValueError("unbounded execution properties")
        lines = raw.splitlines()
        if len(lines) != 1 + len(_TYPED_EMPTY):
            raise ValueError("incomplete execution properties")
        command = _execution(lines[0], expected)
        for line, signature in zip(lines[1:], _TYPED_EMPTY.values(), strict=True):
            value = json.loads(line.decode("utf-8", "strict"), object_pairs_hook=_unique_object)
            if (type(value) is not dict or set(value) != {"type", "data"}
                    or value["type"] != signature or type(value["data"]) is not list or value["data"]):
                raise ValueError("extra command or environment file is configured")
        return command
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise FleetUnavailable("work auxiliary execution properties unavailable") from exc


@dataclass(frozen=True)
class WorkState:
    invocation: str
    state: str
    substate: str
    main_pid: int
    exec_pid: int
    code: int
    status: int
    start: int
    exit: int

    def execution(self) -> tuple[int, int, int, int, int]:
        return self.start, self.exit, self.exec_pid, self.code, self.status


class WorkController:
    """Own one work-scope guard; borrow the actual fleet resource guard."""

    def __init__(self, policy: WorkPolicy, resource_guard: resources.FleetResourceGuard,
                 roles: tuple[identity.RoleIdentity, ...]):
        _policy(policy)
        if sys.platform != "linux" or type(resource_guard) is not resources.FleetResourceGuard:
            raise FleetUnavailable("work controller requires Linux and concrete fleet resources")
        self.policy, self.resources, self.roles = policy, resource_guard, roles
        self._original_policy, self._resource_policy = policy, resource_guard.policy
        self._original_resources, self._original_roles = resource_guard, roles
        self.active: WorkLifetime | None = None
        self.closed = False
        self._stack = ExitStack()
        try:
            self._binding()
            self.scope = self._stack.enter_context(groups.CgroupPopulationGuard(policy.scope))
            self._scope_identity = self.scope.identity
            self.proc = os.open(account._PROC, account._FLAGS | os.O_DIRECTORY)
            self._stack.callback(os.close, self.proc)
            self._proc_mount = groups._mount_id(self.proc)
            self._check()
        except BaseException:
            self._stack.close()
            raise

    def _binding(self) -> None:
        p, capacity = self.policy, self.resources.policy
        if (self.closed or p is not self._original_policy or capacity is not self._resource_policy
                or self.resources is not self._original_resources or self.roles is not self._original_roles
                or capacity.context != (*p.host_context[:2], p.cgroup_namespace)
                or PurePosixPath(p.scope).parent != PurePosixPath(capacity.aggregate.cgroup)
                or PurePosixPath(p.scope).name != PurePosixPath(capacity.aggregate.cgroup).name[:-6] + "-work.slice"
                or any(service._overlap(p.scope, b.cgroup) for b in (capacity.control, *capacity.roles))
                or any(p.uid == role.uid or p.selection.source_owner_uid == role.uid for role in self.roles)):
            raise FleetUnavailable("work policy differs from reserved fleet boundaries")
        if self.resources.require_roles(self.roles) is not None:
            raise FleetUnavailable("resource reconciliation returned an unexpected value")

    def _check(self) -> None:
        self._binding()
        p = self.policy
        if (os.getresuid() != (0, 0, 0) or os.getresgid() != (0, 0, 0)
                or account._validate_proc(self.proc) != p.host_context
                or groups._mount_id(self.proc) != self._proc_mount
                or groups._context() != (*p.host_context[:2], p.cgroup_namespace)):
            raise FleetUnavailable("work observer requires reviewed root host context")
        for name, expected in (("mnt", p.host_context[1]), ("pid", p.host_context[2]), ("cgroup", p.cgroup_namespace)):
            if service._namespace(1, name) != expected:
                raise FleetUnavailable("work observer is outside PID1 host namespaces")
        if service.launch._namespace("user") != service._namespace(1, "user"):
            raise FleetUnavailable("work observer is outside the host user namespace")
        if self.scope.observe().identity != self._scope_identity:
            raise FleetUnavailable("original work scope changed")

    def _account_policy(self) -> None:
        p = self.policy
        try:
            user = pwd.getpwuid(p.uid)
            if (user.pw_uid != p.uid or user.pw_gid != p.gid
                    or set(os.getgrouplist(user.pw_name, p.gid)) != {p.gid}):
                raise FleetUnavailable("dedicated work account/group membership changed")
            for role in self.roles:
                runner = pwd.getpwuid(role.uid)
                if (runner.pw_uid != role.uid or runner.pw_gid == p.gid
                        or p.gid in os.getgrouplist(runner.pw_name, runner.pw_gid)):
                    raise FleetUnavailable("work group shared with a CI account")
        except (OSError, KeyError, ValueError) as exc:
            raise FleetUnavailable("work account/group lookup unavailable") from exc

    def _tool(self, name: str, argv: tuple[str, ...]) -> bytes:
        self._check()
        budget = account._Budget()
        pin = {"run":self.policy.systemd_run_sha256, "ctl":self.policy.systemctl_sha256,
               "bus":self.policy.busctl_sha256}[name]
        try:
            with protected._anchored(_TOOLS[name], "file") as fd:
                queries._binary(fd, pin, budget)
                raw = queries._query(fd, argv, budget, 65536)
                queries._binary(fd, pin, budget)
            self._check()
            budget.check()
            return raw
        except (OSError, ValueError, TypeError, RecursionError) as exc:
            raise FleetUnavailable("work manager operation unavailable") from exc

    def _row(self) -> dict[str, str]:
        return _unit_fields(self._tool("ctl", (_TOOLS["ctl"], "--system", "--no-ask-password",
            "show", UNIT, "--all", "--no-pager", "--property=" + ",".join(sorted(_FIELDS)))))

    def _decode_state(self, row: dict[str, str], args: tuple[str, ...]) -> WorkState:
        p = self.policy
        expected = {**_STATIC, **_access_paths(p, args), **dict.fromkeys(_EMPTY, ""), "User":str(p.uid), "Group":str(p.gid),
            "WorkingDirectory":p.working_directory, "Slice":PurePosixPath(p.scope).name,
            "ControlGroup":p.scope + "/" + UNIT, "Transient":"yes", "LoadState":"loaded",
            "FragmentPath":"/run/systemd/transient/" + UNIT}
        if (_missing(row) or any(row[k] != v for k, v in expected.items())
                or sorted(row["Environment"].split()) != sorted(_ENV)
                or re.fullmatch(r"[0-9a-f]{32}", row["InvocationID"]) is None or row["InvocationID"] == "0" * 32
                or (row["ActiveState"], row["SubState"]) not in {("active", "running"), ("active", "exited"),
                                                                       ("failed", "failed"), ("inactive", "dead")}):
            raise FleetUnavailable("work service differs from fixed execution policy")
        for key in ("MainPID", "ExecMainPID", "ExecMainCode", "ExecMainStatus",
                    "ExecMainStartTimestampMonotonic", "ExecMainExitTimestampMonotonic"):
            maximum = 2**64 if key.endswith("Monotonic") else 2**31
            if re.fullmatch(r"0|[1-9][0-9]{0,19}", row[key]) is None or int(row[key]) >= maximum:
                raise FleetUnavailable("work service numeric status unavailable")
        state = WorkState(row["InvocationID"], row["ActiveState"], row["SubState"], int(row["MainPID"]),
            int(row["ExecMainPID"]), int(row["ExecMainCode"]), int(row["ExecMainStatus"]),
            int(row["ExecMainStartTimestampMonotonic"]), int(row["ExecMainExitTimestampMonotonic"]))
        if (state.exec_pid <= 1 or state.start == 0 or state.main_pid not in {0, state.exec_pid}
                or (state.exit != 0 and state.exit < state.start)
                or state.code not in {0, 1, 2, 3} or state.status > 255
                or (state.code == 0 and (state.exit != 0 or state.status != 0))
                or (state.code != 0 and (state.exit == 0 or state.main_pid != 0))
                or (state.substate != "running" and (state.main_pid != 0 or state.code == 0))):
            raise FleetUnavailable("inconsistent work execution status")
        return state

    def _live_process(self, state: WorkState) -> None:
        """Read actual live credentials/placement; never use PID exit for cleanup."""
        if state.main_pid == 0:
            return
        probe = identity.LinuxIdentityProbe()
        try:
            with ExitStack() as stack:
                fd = probe.open_pidfd(state.main_pid)
                stack.callback(probe.close_pidfd, fd)
                if probe.pidfd_pid(fd) != state.main_pid or not probe.pidfd_alive(fd):
                    raise FleetUnavailable("live work process unavailable")
                process = probe.process(state.main_pid)
                directory = os.open(str(state.main_pid), account._FLAGS | os.O_DIRECTORY, dir_fd=self.proc)
                stack.callback(os.close, directory)
                fields = {}
                for line in identity._read_at(directory, "status").splitlines():
                    key, sep, value = line.partition(":")
                    if not sep or key in fields:
                        raise FleetUnavailable("malformed live work status")
                    fields[key] = value.strip()
                if (process.uids != (self.policy.uid,) * 4 or process.gids != (self.policy.gid,) * 4
                        or not subtree._within(self.policy.scope + "/" + UNIT, process.cgroup)
                        or "Groups" not in fields or fields["Groups"].split() not in ([], [str(self.policy.gid)])
                        or fields.get("NoNewPrivs") != "1"
                        or any(fields.get(k) != "0" * 16 for k in
                               ("CapInh", "CapPrm", "CapEff", "CapBnd", "CapAmb"))
                        or probe.process(state.main_pid) != process or not probe.pidfd_alive(fd)):
                    raise FleetUnavailable("live work credentials or placement differ")
        except (OSError, ValueError) as exc:
            raise FleetUnavailable("live work process observation unavailable") from exc

    def _state(self, args: tuple[str, ...]) -> WorkState:
        before = self._decode_state(self._row(), args)
        raw = self._tool("bus", (_TOOLS["bus"], "--json=short", "--auto-start=no", "get-property",
            "org.freedesktop.systemd1", UNIT_PATH, "org.freedesktop.systemd1.Service", "ExecStartEx", *_TYPED_EMPTY))
        execution = _executions(raw, args)
        after = self._decode_state(self._row(), args)
        if ((before.invocation, before.exec_pid, before.start) != (after.invocation, after.exec_pid, after.start)
                or execution not in {before.execution(), after.execution()}
                or (before.code != 0 and before.execution() != after.execution())
                or (before.substate != "running" and before != after)):
            raise FleetUnavailable("work service changed across execution query")
        self._live_process(after)
        return after

    def _empty(self) -> None:
        self._check()
        self._account_policy()
        p = self.policy
        if account.require_account_baseline(p.uid, (), expected_context=p.host_context) is not None:
            raise FleetUnavailable("work account reconciliation returned an unexpected value")
        if subtree.require_subtree_baseline(p.scope, (), expected_context=p.host_context,
                                           cgroup_namespace=p.cgroup_namespace) is not None:
            raise FleetUnavailable("work subtree reconciliation returned an unexpected value")
        self.scope.require_empty()
        if account.require_account_baseline(p.uid, (), expected_context=p.host_context) is not None:
            raise FleetUnavailable("work account reconciliation returned an unexpected value")
        self._check()

    def require_idle(self) -> None:
        """No history adoption; a missing unit still requires full kernel cleanup."""
        if self.active is not None:
            raise FleetBusy("work attempt still retained")
        self._empty()
        if not _missing(self._row()):
            raise FleetBusy("work unit already exists; independent reconciliation required")
        self._empty()

    def launch(self, args: list[str]) -> WorkLifetime:
        """Launch only after the coordinator holds EX and label withdrawal passed."""
        command = launch_command(self.policy, args)
        self.require_idle()
        source = self._select_source(args)
        try:
            source.check()
            self._check()
            result = WorkLifetime(self, _argv(args), source)
        except BaseException:
            source.close()
            raise
        self.active = result  # RPC failure may still leave the service running.
        self._tool("run", command)
        source.check()
        first = self._state(result.argv)
        if first.exec_pid <= 1:
            raise FleetUnavailable("work service never established an execution record")
        result.invocation, result.pid = first.invocation, first.exec_pid
        result._origin = (first.invocation, first.exec_pid, first.start)
        result._state()
        return result

    def _select_source(self, args: list[str]) -> selection.SelectedWork:
        return selection.SelectedWork(self.policy.selection, args, uid=self.policy.uid, gid=self.policy.gid)

    def require_finished(self, work: WorkLifetime) -> None:
        """Reconcile original terminal work without stopping or releasing anything."""
        if self.active is not work or work.is_alive():
            raise FleetBusy("original work or descendants remain")
        self._empty()
        if work.is_alive():
            raise FleetBusy("work became populated during cleanup")

    def finish(self, work: WorkLifetime) -> None:
        """Stop only the owned empty terminal unit after all coordinator predicates."""
        self.require_finished(work)
        self._tool("ctl", (_TOOLS["ctl"], "--system", "--no-ask-password", "stop", UNIT))
        row = self._row()
        if not _missing(row):
            raise FleetUnavailable("owned work unit still retained after stop; reconcile before release")
        self._empty()
        work._check_source()
        work.finished = True

    def close(self) -> None:
        """Release observer descriptors only; never stop live or uncertain work."""
        if not self.closed:
            self.closed = True
            try:
                if self.active is not None: self.active._source.close()
            finally:
                self._stack.close()

    def __enter__(self) -> WorkController:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


class WorkLifetime:
    """Original unit/scope lifetime; pid is diagnostic, never identity authority."""

    def __init__(self, owner: WorkController, argv: tuple[str, ...], source: selection.SelectedWork):
        self.owner, self.argv = owner, argv
        self._original_owner, self._original_argv = owner, argv
        self.source = self._source = source
        self._origin: tuple[str, int, int] | None = None
        self.invocation: str | None = None
        self.pid = 0
        self.closed = self.finished = False

    def _check_source(self) -> None:
        if self.source is not self._source:
            raise FleetUnavailable("original work selection observer displaced")
        self._source.check()

    def _state(self) -> WorkState:
        if (self.closed or self.finished or self.owner is not self._original_owner
                or self.owner.active is not self or self._origin is None or self.argv is not self._original_argv
                or self.source is not self._source):
            raise FleetUnavailable("original work invocation is unavailable")
        self.owner._check()
        self._check_source()
        state = self.owner._state(self.argv)
        self._check_source()
        if (state.invocation, state.exec_pid, state.start) != self._origin:
            raise FleetUnavailable("original work invocation changed")
        return state

    def is_alive(self) -> bool:
        state = self._state()
        population = self.owner.scope.observe()
        if population.identity != self.owner._scope_identity or population.first.frozen or population.last.frozen:
            raise FleetUnavailable("original work scope is changed or frozen")
        after = self._state()
        return (state.substate == "running" or after.substate == "running"
                or population.first.populated or population.last.populated)

    def close(self) -> None:
        """No StopUnit here: broker shutdown must preserve running work."""
        if not self.closed:
            self.closed = True
            if self.finished and self.owner.active is self:
                self._source.close()
                self.owner.active = None


class LabelWithdrawal(Protocol):
    """Operator-owned label transactions, never a CI request Boolean."""

    def require_withdrawn(self) -> None: ...
    def withdraw(self) -> None: ...
    def restore(self, coordinator: FleetCoordinator) -> None: ...


class WorkReadiness:
    """Concrete work portion of Readiness; other coordinator guards stay mandatory."""

    def __init__(self, work: WorkController, labels: LabelWithdrawal):
        if type(work) is not WorkController or any(not callable(getattr(labels, method, None))
                for method in ("require_withdrawn", "withdraw", "restore")):
            raise FleetUnavailable("work Readiness requires its controller and explicit label evidence")
        self.work, self.labels = work, labels

    def startup(self) -> None:
        self.work.require_idle()

    def before_ci(self, role: object, identity: object) -> None:
        self.work.require_idle()

    def after_ci(self, role: object, identity: object) -> None:
        self.work.require_idle()

    def before_work(self) -> None:
        self.work.require_idle()
        if self.labels.require_withdrawn() is not None:
            raise FleetUnavailable("label withdrawal returned an unexpected value")
        self.work.require_idle()

    def launch_work(self, argv: list[str]) -> WorkLifetime:
        return self.work.launch(argv)

    def after_work(self, identity: Lifetime) -> None:
        if type(identity) is not WorkLifetime or identity.owner is not self.work:
            raise FleetUnavailable("work lifetime does not belong to this adapter")
        self.work.require_finished(identity)

    def finish_work(self, identity: Lifetime) -> None:
        if type(identity) is not WorkLifetime or identity.owner is not self.work:
            raise FleetUnavailable("work lifetime does not belong to this adapter")
        self.work.finish(identity)

    def before_resume(self) -> None:
        self.work.require_idle()

    def drain_admission(self, coordinator: FleetCoordinator) -> None:
        """Keep the operator protocol on its explicit label withdrawal path."""
        if coordinator.readiness is not self:
            raise FleetUnavailable("work label adapter differs from the coordinator")
        if self.labels.withdraw() is not None:
            raise FleetUnavailable("label withdrawal returned an unexpected value")

    def resume_admission(self, coordinator: FleetCoordinator) -> None:
        """The label transaction owns readiness, EX and the final gate opening."""
        if coordinator.readiness is not self:
            raise FleetUnavailable("work label adapter differs from the coordinator")
        if self.labels.restore(coordinator) is not None:
            raise FleetUnavailable("label restoration returned an unexpected value")
