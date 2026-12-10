"""Tracked work service contracts; native privileged execution is not a fixture."""

from dataclasses import replace
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace
from typing import Any

import pytest

import swan_fleet_work as work
from swan_fleet_gate import FleetBusy, FleetGate, FleetUnavailable
from swan_fleet_coordinator import FleetCoordinator, Peer, Readiness as ReadinessProtocol
from test_swan_fleet_coordinator import (InjectedDefaultDaemonGuard, InjectedHostActivityGuard,
    InjectedListenerRegistry, fleet)  # noqa: F401
from test_swan_fleet_cgroups import scope  # noqa: F401
from test_swan_fleet_resources import fleet_resources, configured_roles  # noqa: F401
from test_swan_fleet_work_selection import policy as selection_policy  # noqa: F401

pytestmark = pytest.mark.skipif(work.sys.platform != "linux", reason="Linux work service contract")


def profile():
    commands = tuple(work.selection.WorkCommand(args, "e" * 64, ("scripts/fixture.py",), (), ("/home/user/output",))
        for args in (("/usr/bin/true",), ("/usr/bin/printf", "%s", "$HOME; untouched")))
    selected = work.selection.SelectionPolicy("/home/user/c-models", "1" * 40, "2" * 40,
        1000, "d" * 64, commands)
    return work.WorkPolicy(2100, 2100, "/compute.slice/compute-work.slice",
        "/home/user/c-models", ("00000000-b2fe-47ec-88c2-6fbf9bbafc56", (4, 100), (4, 101)),
        (4, 102), "a" * 64, "b" * 64, "c" * 64, selected)


_native_live_process = work.WorkController._live_process
_native_select_source = work.WorkController._select_source


def test_unlisted_work_is_denied_before_manager_launch(controller):
    subject, manager = controller
    with pytest.raises(FleetUnavailable): subject.launch(["/usr/bin/false"])
    assert subject.active is None and not any(name == "run" for name, _ in manager.calls)


def test_source_selection_failure_precedes_manager_launch(controller, monkeypatch):
    subject, manager = controller
    def unavailable(args): raise FleetUnavailable("source unavailable")
    monkeypatch.setattr(subject, "_select_source", unavailable, raising=False)
    with pytest.raises(FleetUnavailable): subject.launch(["/usr/bin/true"])
    assert subject.active is None and not any(name == "run" for name, _ in manager.calls)


def test_work_filesystem_view_is_readonly_except_reviewed_outputs():
    command = work.launch_command(profile(), ["/usr/bin/true"])
    assert "--property=ProtectSystem=strict" in command
    assert "--property=ProtectHome=read-only" in command
    assert "--property=ReadOnlyPaths=/home/user/c-models" in command
    assert "--property=ReadWritePaths=/home/user/output" in command


def test_work_argv_is_literal_and_service_lifetime_covers_descendants():
    args = ["/usr/bin/printf", "%s", "$HOME; untouched"]
    command = work.launch_command(profile(), args)
    assert command[-4:] == ("--", *args)
    assert "--expand-environment=no" in command
    assert "--property=ExitType=cgroup" in command
    assert "--property=RemainAfterExit=yes" in command
    assert "--property=Restart=no" in command
    assert not any(arg in {"--scope", "--pipe", "--wait", "--collect"} for arg in command)


@pytest.mark.parametrize("args", [[], ["true"], ["/bin/true", "\0"], ["/bin/true", "x" * 2049]])
def test_work_requires_bounded_explicit_command(args):
    with pytest.raises(FleetUnavailable): work.launch_command(profile(), args)


@pytest.mark.parametrize("args", [None, True, ("/bin/true",), ["/bin/true", ""],
    ["/bin/true", 1], ["/bin/true", "\ud800"], ["/bin/../bin/true"], ["/bin/true"] * 129])
def test_other_malformed_argv_is_rejected(args):
    with pytest.raises(FleetUnavailable): work.launch_command(profile(), args)


@pytest.mark.parametrize("key,value", [("uid", 0), ("gid", 0), ("uid", True), ("gid", 2**32),
    ("scope", "/compute.slice/other.slice"), ("scope", "/compute.slice/%n-work.slice"),
    ("working_directory", "relative"), ("working_directory", "/work/../work"),
    ("host_context", ("bad", (1, 2), (1, 3))), ("cgroup_namespace", (True, 1)),
    ("systemctl_sha256", "A" * 64), ("systemd_run_sha256", ""), ("busctl_sha256", None)])
def test_invalid_explicit_policy_cannot_build_a_launch(key, value):
    with pytest.raises(FleetUnavailable): work.launch_command(replace(profile(), **{key: value}), ["/bin/true"])


def missing_fields():
    row = dict.fromkeys(work._FIELDS, "")
    row.update(Id=work.UNIT, LoadState="not-found", ActiveState="inactive", SubState="dead",
               MainPID="0", ExecMainPID="0", Transient="no", NeedDaemonReload="no")
    return row


def live_fields(p, *, terminal=False):
    row = {**dict.fromkeys(work._FIELDS, ""), **work._STATIC,
        **work._access_paths(p, p.selection.commands[0].argv)}
    row.update(Id=work.UNIT, LoadState="loaded", ActiveState="active",
        SubState="exited" if terminal else "running", InvocationID="a" * 32,
        NeedDaemonReload="no", Transient="yes", ControlGroup=p.scope + "/" + work.UNIT,
        Slice="compute-work.slice", User=str(p.uid), Group=str(p.gid), WorkingDirectory=p.working_directory,
        MainPID="0" if terminal else "123", ExecMainPID="123", ExecMainCode="1" if terminal else "0",
        ExecMainStatus="0", ExecMainStartTimestampMonotonic="100", ExecMainExitTimestampMonotonic="200" if terminal else "0",
        Environment=" ".join(work._ENV), FragmentPath="/run/systemd/transient/" + work.UNIT)
    return row


def raw_fields(row):
    return "".join(f"{key}={value}\n" for key, value in sorted(row.items())).encode()


def execution_fields(row, args):
    return {"type":"a(sasasttttuii)", "data":[[args[0], list(args), ["no-env-expand"],
        1000, int(row["ExecMainStartTimestampMonotonic"]), 2000 if row["ExecMainCode"] != "0" else 0,
        int(row["ExecMainExitTimestampMonotonic"]), int(row["ExecMainPID"]),
        int(row["ExecMainCode"]), int(row["ExecMainStatus"])]]}


def execution_reply(row, args):
    return b"\n".join(json.dumps(value).encode() for value in [execution_fields(row, args),
        *({"type":signature, "data":[]} for signature in work._TYPED_EMPTY.values())]) + b"\n"


def changed_execution(result, change):
    lines = result.splitlines()
    value = json.loads(lines[0])
    change(value["data"][0])
    return b"\n".join([json.dumps(value).encode(), *lines[1:]]) + b"\n"


class InjectedManager:
    """Explicit service/privilege seam. No native systemd start or stop occurs."""

    def __init__(self, controller):
        self.controller = controller
        self.row = missing_fields()
        self.args = ("/usr/bin/true",)
        self.fast = False
        self.calls = []

    def tool(self, name, argv):
        self.controller._check()
        self.calls.append((name, argv))
        if name == "run":
            self.args = argv[argv.index("--") + 1:]
            self.row = live_fields(self.controller.policy, terminal=self.fast)
            return b""
        if name == "bus":
            return execution_reply(self.row, self.args)
        if "stop" in argv:
            self.row = missing_fields()
            return b""
        return raw_fields(self.row)

    def terminal(self):
        self.row.update(MainPID="0", SubState="exited", ExecMainCode="1", ExecMainExitTimestampMonotonic="200")

    def stops(self):
        return [argv for name, argv in self.calls if name == "ctl" and "stop" in argv]


class InjectedSelection:
    """Explicit source/file positive seam; separate tests use the actual guard."""

    def __init__(self, args):
        self.argv = tuple(args)
        self.closed = False
        self.checks = 0
        self.fail_at = None

    def check(self):
        self.checks += 1
        if self.closed or self.checks == self.fail_at:
            raise FleetUnavailable("injected selection custody loss")

    def close(self): self.closed = True


@pytest.fixture
def controller(fleet_resources, monkeypatch):
    """Actual retained FDs/resources; host root/NSS/global censuses/service are injected."""
    p = replace(profile(), host_context=(*fleet_resources.context[:2], (1, 4)),
                cgroup_namespace=fleet_resources.context[2])
    root = work.groups._ROOT / p.scope.lstrip("/")
    root.mkdir(mode=0o755)
    for name, raw in {"cgroup.type":b"domain\n", "cgroup.events":b"populated 0\nfrozen 0\n"}.items():
        (root / name).write_bytes(raw)
        (root / name).chmod(0o644)
    monkeypatch.setattr(work.os, "getresuid", lambda: (0, 0, 0))
    monkeypatch.setattr(work.os, "getresgid", lambda: (0, 0, 0))
    monkeypatch.setattr(work.account, "_validate_proc", lambda fd: p.host_context)
    monkeypatch.setattr(work.service, "_namespace", lambda pid, name:
        {"mnt":p.host_context[1], "pid":p.host_context[2], "cgroup":p.cgroup_namespace, "user":(2, 3)}[name])
    monkeypatch.setattr(work.service.launch, "_namespace", lambda name: (2, 3))
    monkeypatch.setattr(work.pwd, "getpwuid", lambda uid: SimpleNamespace(pw_name=f"u{uid}", pw_uid=uid, pw_gid=uid))
    monkeypatch.setattr(work.os, "getgrouplist", lambda name, gid: [gid])
    monkeypatch.setattr(work.account, "require_account_baseline", lambda uid, expected, **kwargs: None)
    monkeypatch.setattr(work.subtree, "require_subtree_baseline", lambda root, expected, **kwargs: None)
    # These tests validate manager evidence/lifetime, not actual privileged work credentials.
    monkeypatch.setattr(work.WorkController, "_live_process", lambda self, state: None)
    monkeypatch.setattr(work.WorkController, "_select_source", lambda self, args: InjectedSelection(args))
    with work.resources.FleetResourceGuard(fleet_resources) as guard:
        with work.WorkController(p, guard, configured_roles(fleet_resources)) as subject:
            manager = InjectedManager(subject)
            monkeypatch.setattr(subject, "_tool", manager.tool)
            yield subject, manager


@pytest.mark.parametrize("terminal", [False, True])
def test_complete_typed_execution_matches_literal_command(terminal):
    args = ("/usr/bin/printf", "%s", "$HOME; untouched")
    row = live_fields(profile(), terminal=terminal)
    assert work._execution(json.dumps(execution_fields(row, args)).encode(), args) == (
        100, 200 if terminal else 0, 123, 1 if terminal else 0, 0)


@pytest.mark.parametrize("fault", ["type", "empty", "duplicate_command", "path", "argv", "expanded", "flags",
    "privileged", "row", "boolean", "negative", "huge", "zero_start", "pid", "nonfinite"])
def test_typed_execution_rejects_malformed_or_reinterpreted_command(fault):
    args = ("/usr/bin/true",)
    value: Any = execution_fields(live_fields(profile()), args)
    row = value["data"][0]
    if fault == "type": value["type"] = "a(sasbttttuii)"
    elif fault == "empty": value["data"] = []
    elif fault == "duplicate_command": value["data"].append(row)
    elif fault == "path": row[0] = "/usr/bin/false"
    elif fault == "argv": row[1].append("extra")
    elif fault == "expanded": row[2] = []
    elif fault == "flags": row[2] = ["no-env-expand", "ignore-failure"]
    elif fault == "privileged": row[2] = ["no-env-expand", "fully-privileged"]
    elif fault == "row": row.append(0)
    elif fault == "boolean": row[7] = True
    elif fault == "negative": row[8] = -1
    elif fault == "huge": row[4] = 2**64
    elif fault == "zero_start": row[4] = 0
    elif fault == "pid": row[7] = 1
    else: row[4] = float("inf")
    with pytest.raises(FleetUnavailable): work._execution(json.dumps(value).encode(), args)


@pytest.mark.parametrize("raw", [b"", b"x" * 65537, b"\xff", b"{", b"[]",
    b'{"type":"x","type":"y","data":[]}', b"[" * 1100 + b"]" * 1100])
def test_execution_json_is_bounded_unique_and_typed(raw):
    with pytest.raises(FleetUnavailable): work._execution(raw, ("/usr/bin/true",))


@pytest.mark.parametrize("fault", ["missing", "extra", "duplicate", "bad_id", "job", "reload", "newline", "utf8"])
def test_unit_property_framing_is_exact(fault):
    row = missing_fields()
    if fault == "missing": del row["Id"]
    elif fault == "extra": row["Unknown"] = ""
    elif fault == "bad_id": row["Id"] = "other.service"
    elif fault == "job": row["Job"] = "1"
    elif fault == "reload": row["NeedDaemonReload"] = "yes"
    raw = raw_fields(row)
    if fault == "duplicate": raw += b"MainPID=0\n"
    elif fault == "newline": raw = raw[:-1]
    elif fault == "utf8": raw += b"\xff\n"
    with pytest.raises(FleetUnavailable): work._unit_fields(raw)


@pytest.mark.parametrize("key,value", [("LoadState", "masked"), ("ActiveState", "active"),
    ("SubState", "running"), ("MainPID", "123"), ("ExecMainPID", "123"),
    ("InvocationID", "a" * 32), ("ControlGroup", "/compute.slice"), ("Transient", "yes")])
def test_missing_unit_cannot_mask_inconsistent_state(key, value):
    row = missing_fields()
    row[key] = value
    with pytest.raises(FleetUnavailable): work._missing(row)


@pytest.mark.parametrize("key,value", [("Type", "simple"), ("ExitType", "main"), ("RemainAfterExit", "no"),
    ("Restart", "always"), ("User", "0"), ("Group", "0"), ("NoNewPrivileges", "no"),
    ("ProtectControlGroups", "no"), ("Delegate", "yes"), ("DynamicUser", "yes"),
    ("CapabilityBoundingSet", "cap_sys_admin"), ("AmbientCapabilities", "cap_setuid"),
    ("ExecStartPre", "unexpected"), ("ExecStop", "unexpected"), ("EnvironmentFiles", "/etc/unreviewed"),
    ("PassEnvironment", "SECRET"), ("PAMName", "login"), ("SupplementaryGroups", "docker"),
    ("DropInPaths", "/etc/systemd/system/extra.conf"), ("WorkingDirectory", "/other"),
    ("Slice", "control.slice"), ("ControlGroup", "/control.slice/job.service"),
    ("Environment", "PATH=/wrong"), ("FragmentPath", "/etc/systemd/system/c-models-work.service"),
    ("InvocationID", "0" * 32), ("InvocationID", "bad"), ("Transient", "no"),
    ("SubState", "auto-restart"), ("MainPID", "124"), ("ExecMainPID", "0"),
    ("ExecMainStartTimestampMonotonic", "0"), ("ExecMainCode", "7"), ("ExecMainStatus", "256"),
    ("ExecMainStatus", "01"), ("ExecMainStatus", "-1"), ("MainPID", str(2**32))])
def test_service_property_drift_is_not_work_identity(controller, key, value):
    subject, manager = controller
    manager.row = live_fields(subject.policy)
    manager.row[key] = value
    with pytest.raises(FleetUnavailable): subject._state(manager.args)


@pytest.mark.parametrize("fault", ["invocation", "pid", "start", "restart", "exec_status", "command"])
def test_execution_query_is_bracketed_by_original_service(controller, monkeypatch, fault):
    subject, manager = controller
    manager.row = live_fields(subject.policy, terminal=fault == "restart")
    original = manager.tool
    def query(name, argv):
        result = original(name, argv)
        if name == "bus":
            if fault == "invocation": manager.row["InvocationID"] = "b" * 32
            elif fault == "pid": manager.row.update(MainPID="124", ExecMainPID="124")
            elif fault == "start": manager.row["ExecMainStartTimestampMonotonic"] = "101"
            elif fault == "restart": manager.row = live_fields(subject.policy)
            elif fault == "exec_status":
                result = changed_execution(result, lambda row: row.__setitem__(-1, 42))
            else:
                result = changed_execution(result, lambda row: row.__setitem__(1, ["/usr/bin/false"]))
        return result
    monkeypatch.setattr(subject, "_tool", query)
    with pytest.raises(FleetUnavailable): subject._state(manager.args)


def test_normal_exit_between_queries_preserves_original_execution(controller, monkeypatch):
    subject, manager = controller
    manager.row = live_fields(subject.policy)
    original = manager.tool
    def query(name, argv):
        result = original(name, argv)
        if name == "bus": manager.terminal()
        return result
    monkeypatch.setattr(subject, "_tool", query)
    assert subject._state(manager.args).substate == "exited"


@pytest.mark.parametrize("fast", [False, True])
def test_launch_retains_scope_and_record_then_finishes_owned_empty_work(controller, fast):
    subject, manager = controller
    manager.fast = fast
    subject.require_idle()
    lifetime = subject.launch(["/usr/bin/true"])
    assert lifetime.pid == 123 and lifetime.invocation == "a" * 32
    assert lifetime.is_alive() is not fast
    assert subject.active is lifetime
    with pytest.raises(FleetBusy): subject.require_idle()
    manager.terminal()
    subject.require_finished(lifetime)
    assert not manager.stops() and not lifetime.finished
    subject.finish(lifetime)
    assert len(manager.stops()) == 1 and lifetime.finished
    lifetime.close()
    assert subject.active is None
    subject.require_idle()


@pytest.mark.parametrize("populated", [True, False])
def test_leader_exit_cannot_release_populated_or_frozen_scope(controller, populated):
    subject, manager = controller
    lifetime = subject.launch(["/usr/bin/true"])
    manager.terminal()
    path = work.groups._ROOT / subject.policy.scope.lstrip("/") / "cgroup.events"
    path.write_text("populated 1\nfrozen 0\n" if populated else "populated 0\nfrozen 1\n")
    if populated:
        assert lifetime.is_alive()
        with pytest.raises(FleetBusy): subject.require_finished(lifetime)
    else:
        with pytest.raises(FleetUnavailable): lifetime.is_alive()
    assert not manager.stops() and not lifetime.finished


@pytest.mark.parametrize("boundary", ["account", "subtree", "late_account"])
@pytest.mark.parametrize("fault", ["busy", "unknown", "unexpected"])
def test_cleanup_reconciles_escaped_accounts_and_all_uid_subtree(controller, monkeypatch, boundary, fault):
    subject, manager = controller
    lifetime = subject.launch(["/usr/bin/true"])
    manager.terminal()
    calls = 0
    def census(*args, **kwargs):
        nonlocal calls
        calls += 1
        if boundary == "late_account" and calls == 1: return None
        if fault == "unexpected": return True
        raise (FleetBusy if fault == "busy" else FleetUnavailable)("retained residue or unknown census")
    target = work.subtree if boundary == "subtree" else work.account
    monkeypatch.setattr(target, "require_subtree_baseline" if boundary == "subtree" else "require_account_baseline", census)
    with pytest.raises(FleetBusy if fault == "busy" else FleetUnavailable): subject.finish(lifetime)
    assert not manager.stops() and subject.active is lifetime


def test_missing_unit_does_not_bypass_idle_kernel_cleanup(controller, monkeypatch):
    subject, manager = controller
    def busy(*args, **kwargs): raise FleetBusy("escaped account task")
    monkeypatch.setattr(work.account, "require_account_baseline", busy)
    with pytest.raises(FleetBusy): subject.require_idle()
    assert not manager.calls


def test_current_unit_without_history_is_never_adopted(controller):
    subject, manager = controller
    manager.row = live_fields(subject.policy, terminal=True)
    with pytest.raises(FleetBusy): subject.launch(["/usr/bin/true"])
    assert subject.active is None and not any(name == "run" for name, _ in manager.calls)


@pytest.mark.parametrize("point", ["rpc", "record"])
def test_failed_launch_retains_attempt_and_cannot_relaunch(controller, monkeypatch, point):
    subject, manager = controller
    original = manager.tool
    def fail(name, argv):
        result = original(name, argv)
        if name == "run":
            assert subject.active is not None
            if point == "rpc": raise FleetUnavailable("response lost after launch")
            manager.row["InvocationID"] = "bad"
        return result
    monkeypatch.setattr(subject, "_tool", fail)
    with pytest.raises(FleetUnavailable): subject.launch(["/usr/bin/true"])
    assert subject.active is not None and not subject.active.closed
    with pytest.raises(FleetBusy): subject.launch(["/usr/bin/true"])
    assert len([x for x in manager.calls if x[0] == "run"]) == 1 and not manager.stops()


@pytest.mark.parametrize("terminal", [False, True])
def test_shutdown_closes_descriptors_but_never_stops_service(controller, terminal):
    subject, manager = controller
    lifetime = subject.launch(["/usr/bin/true"])
    if terminal: manager.terminal()
    fd = subject.proc
    lifetime.close()
    subject.close()
    subject.close()
    assert not manager.stops()
    assert subject.active is lifetime
    with pytest.raises(OSError): os.fstat(fd)
    with pytest.raises(FleetUnavailable): lifetime.is_alive()


@pytest.mark.parametrize("fault", ["uid", "gid", "supplementary", "ci_primary", "ci_supplementary", "missing"])
def test_nss_account_policy_requires_work_ci_separation(controller, monkeypatch, fault):
    subject, _manager = controller
    original = work.pwd.getpwuid
    def lookup(uid):
        if fault == "missing": raise KeyError(uid)
        row: Any = original(uid)  # The fixture injects mutable NSS rows, not struct_passwd.
        if uid == subject.policy.uid:
            if fault == "uid": row.pw_uid = 0
            elif fault == "gid": row.pw_gid = 0
        elif fault == "ci_primary": row.pw_gid = subject.policy.gid
        return row
    monkeypatch.setattr(work.pwd, "getpwuid", lookup)
    if fault == "supplementary":
        monkeypatch.setattr(work.os, "getgrouplist", lambda name, gid: [gid, 999])
    elif fault == "ci_supplementary":
        monkeypatch.setattr(work.os, "getgrouplist", lambda name, gid: [gid, subject.policy.gid])
    with pytest.raises(FleetUnavailable): subject.require_idle()


@pytest.mark.parametrize("fault", ["policy", "roles", "resources", "context", "root", "gid", "pid1", "userns", "limits"])
def test_retained_binding_and_actual_resource_drift_deny(controller, monkeypatch, fault):
    subject, _manager = controller
    if fault == "policy": subject.policy = replace(subject.policy)
    elif fault == "roles": subject.roles = tuple(replace(role) for role in subject.roles)
    elif fault == "resources": subject.resources = SimpleNamespace(policy=subject.resources.policy)
    elif fault == "context": monkeypatch.setattr(work.account, "_validate_proc", lambda fd: profile().host_context)
    elif fault == "root": monkeypatch.setattr(work.os, "getresuid", lambda: (1, 1, 1))
    elif fault == "gid": monkeypatch.setattr(work.os, "getresgid", lambda: (1, 1, 1))
    elif fault == "pid1": monkeypatch.setattr(work.service, "_namespace", lambda pid, name: (99, 99))
    elif fault == "userns": monkeypatch.setattr(work.service.launch, "_namespace", lambda name: (99, 99))
    else: (work.groups._ROOT / "compute.slice/memory.max").write_bytes(b"max\n")
    with pytest.raises(FleetUnavailable): subject.require_idle()


class InjectedLabels:
    """No actual GitHub write or withdrawal evidence in these tests."""

    def __init__(self): self.calls = 0
    def require_withdrawn(self): self.calls += 1
    def withdraw(self): pass  # Explicit API seam; the concrete controller has separate tests.
    def restore(self, coordinator):
        coordinator.gate.resume(lambda: coordinator._idle_ready(coordinator.readiness.before_resume))


@contextmanager
def _work_fleet(controller, tmp_path):
    subject, manager = controller
    root = tmp_path / "work-gate"
    FleetGate.initialize(root, owner_uid=os.getuid())
    labels = InjectedLabels()
    readiness: ReadinessProtocol = work.WorkReadiness(subject, labels)
    with FleetGate(root, owner_uid=os.getuid()) as gate:
        coordinator = FleetCoordinator(gate, subject.roles, readiness, owner_uid=os.getuid(),
            listener_registry=InjectedListenerRegistry(), resource_guard=subject.resources,
            host_activity_guard=InjectedHostActivityGuard(), default_daemon_guard=InjectedDefaultDaemonGuard())
        try:
            yield coordinator, gate, subject, manager, labels, Peer(os.getpid(), os.getuid(), os.getgid(), -1)
        finally:
            coordinator.close()


@pytest.fixture
def work_fleet(controller, tmp_path):
    with _work_fleet(controller, tmp_path) as result:
        yield result


@pytest.fixture
def selected_work_fleet(controller, selection_policy, tmp_path, monkeypatch):
    """Actual selector/controller/coordinator/flock; native manager/host remain seams."""
    previous, _ = controller
    p = replace(previous.policy, selection=selection_policy, working_directory=selection_policy.repo_root)
    monkeypatch.setattr(work.WorkController, "_select_source", _native_select_source)
    with work.WorkController(p, previous.resources, previous.roles) as subject:
        manager = InjectedManager(subject)
        monkeypatch.setattr(subject, "_tool", manager.tool)
        with _work_fleet((subject, manager), tmp_path) as result:
            yield result


def test_real_selection_is_retained_until_original_work_finishes(selected_work_fleet):
    coordinator, gate, subject, manager, _labels, operator = selected_work_fleet
    coordinator.dispatch(operator, {"action":"work", "argv":list(subject.policy.selection.commands[0].argv)})
    selected = subject.active.source
    assert type(selected) is work.selection.SelectedWork and not selected.closed
    assert gate.status() == {"drained":True, "leased":True}
    selected.check()
    manager.terminal()
    coordinator.poll()
    assert selected.closed and subject.active is None
    assert gate.status() == {"drained":True, "leased":False}
    assert all(Path(pin.path).exists() for pin in selected.command.inputs)
    assert all(Path(path).exists() for path in selected.command.outputs)


def test_actual_selection_rejects_changed_input_before_manager_request(selected_work_fleet):
    coordinator, gate, subject, manager, _labels, operator = selected_work_fleet
    data = Path(subject.policy.selection.commands[0].inputs[0].path)
    data.write_bytes(b"changed input")
    with pytest.raises(FleetUnavailable):
        coordinator.dispatch(operator, {"action":"work", "argv":list(subject.policy.selection.commands[0].argv)})
    assert subject.active is None and not any(name == "run" for name, _ in manager.calls)
    assert coordinator.fatal and gate.status() == {"drained":True, "leased":True}
    assert data.read_bytes() == b"changed input"


def test_shutdown_closes_original_selection_not_a_replacement(selected_work_fleet):
    coordinator, _gate, subject, manager, _labels, operator = selected_work_fleet
    coordinator.dispatch(operator, {"action":"work", "argv":list(subject.policy.selection.commands[0].argv)})
    original = subject.active.source
    foreign = InjectedSelection(list(original.argv))
    assert foreign.argv == original.argv
    subject.active.source = foreign
    try:
        subject.close()
        assert original.closed and not foreign.closed and not manager.stops()
    finally:
        original.close()


def test_selection_replacement_during_stop_cannot_release_ex(selected_work_fleet, monkeypatch):
    coordinator, gate, subject, manager, _labels, operator = selected_work_fleet
    coordinator.dispatch(operator, {"action":"work", "argv":list(subject.policy.selection.commands[0].argv)})
    lifetime = subject.active
    original_source = lifetime.source
    original_tool = manager.tool
    def query(name, argv):
        result = original_tool(name, argv)
        if "stop" in argv: lifetime.source = InjectedSelection(list(original_source.argv))
        return result
    monkeypatch.setattr(subject, "_tool", query)
    manager.terminal()
    try:
        with pytest.raises(FleetUnavailable): coordinator.poll()
        assert coordinator.fatal and gate.status() == {"drained":True, "leased":True}
        assert subject.active is lifetime and not lifetime.finished and not original_source.closed
    finally:
        original_source.close()


@pytest.mark.parametrize("phase", ["launch", "live_poll", "terminal_poll", "after_stop"])
@pytest.mark.parametrize("content", ["source", "input", "output"])
def test_real_custody_loss_preserves_work_and_kernel_ex(selected_work_fleet, monkeypatch, phase, content):
    coordinator, gate, subject, manager, _labels, operator = selected_work_fleet
    p = subject.policy.selection
    source = Path(p.repo_root) / p.commands[0].source_files[0]
    data = Path(p.commands[0].inputs[0].path)
    output = Path(p.commands[0].outputs[0])
    retained = output.with_name("retained-output")
    def change():
        if content == "source": source.write_text("changed source")
        elif content == "input": data.write_bytes(b"changed input")
        else: output.rename(retained)
    original = manager.tool
    def query(name, argv):
        result = original(name, argv)
        if (phase == "launch" and name == "run") or (phase == "after_stop" and "stop" in argv):
            change()
        return result
    monkeypatch.setattr(subject, "_tool", query)
    request = {"action":"work", "argv":list(subject.policy.selection.commands[0].argv)}
    if phase == "launch":
        with pytest.raises(FleetUnavailable) as failure: coordinator.dispatch(operator, request)
    else:
        coordinator.dispatch(operator, request)
        if phase != "live_poll": manager.terminal()
        if phase != "after_stop": change()
        with pytest.raises(FleetUnavailable) as failure: coordinator.poll()
    assert coordinator.fatal and gate.status() == {"drained":True, "leased":True}
    assert subject.active is not None and not subject.active.finished and not subject.active.source.closed
    with (gate.root / "work.lock").open("rb") as fd:
        with pytest.raises(BlockingIOError): fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    assert len(manager.stops()) == (1 if phase == "after_stop" else 0), repr(failure.value)
    assert source.exists() and data.exists() and (retained if content == "output" else output).exists()


def test_actual_work_adapter_reserves_kernel_ex_until_all_cleanup_then_finalize(work_fleet, monkeypatch):
    coordinator, gate, subject, manager, labels, operator = work_fleet
    original = manager.tool
    def query(name, argv):
        if name == "run" or "stop" in argv:
            with (gate.root / "work.lock").open("rb") as fd:
                with pytest.raises(BlockingIOError): fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            assert labels.calls == 1
        return original(name, argv)
    monkeypatch.setattr(subject, "_tool", query)
    coordinator.dispatch(operator, {"action":"work", "argv":["/usr/bin/true"]})
    assert gate.status() == {"drained":True, "leased":True}
    coordinator.poll()
    assert not manager.stops()
    manager.terminal()
    coordinator.poll()
    assert len(manager.stops()) == 1 and subject.active is None
    assert gate.status() == {"drained":True, "leased":False}
    coordinator.dispatch(operator, {"action":"resume"})
    assert gate.status() == {"drained":False, "leased":False}


@pytest.mark.parametrize("fault", ["unknown", "unexpected"])
def test_label_failure_cannot_launch_work(work_fleet, monkeypatch, fault):
    coordinator, gate, _subject, manager, labels, operator = work_fleet
    def denied():
        if fault == "unexpected": return True
        raise FleetUnavailable("label transaction failed")
    monkeypatch.setattr(labels, "require_withdrawn", denied)
    with pytest.raises(FleetUnavailable): coordinator.dispatch(operator, {"action":"work", "argv":["/usr/bin/true"]})
    assert not any(name == "run" for name, _ in manager.calls)
    assert gate.status() == {"drained":True, "leased":False}


@pytest.mark.parametrize("point", ["after_work", "finish_work", "foreign", "default", "resources", "role"])
def test_cleanup_failure_holds_real_ex_and_does_not_stop_work(work_fleet, monkeypatch, point):
    coordinator, gate, subject, manager, _labels, operator = work_fleet
    coordinator.dispatch(operator, {"action":"work", "argv":["/usr/bin/true"]})
    manager.terminal()
    def fail(*args): raise FleetUnavailable("cleanup predicate failed")
    target, name = {"after_work":(coordinator.readiness, "after_work"),
        "finish_work":(coordinator.readiness, "finish_work"), "foreign":(coordinator.host_activity_guard, "require_idle"),
        "default":(coordinator.default_daemon_guard, "require_idle"), "resources":(subject.resources, "require_roles"),
        "role":(coordinator.listener_registry, "require_idle")}[point]
    monkeypatch.setattr(target, name, fail)
    with pytest.raises(FleetUnavailable): coordinator.poll()
    assert coordinator.fatal and gate.status() == {"drained":True, "leased":True}
    assert not manager.stops() and subject.active is not None and not subject.active.closed


def test_coordinator_shutdown_never_calls_work_finalizer(work_fleet):
    coordinator, gate, subject, manager, _labels, operator = work_fleet
    coordinator.dispatch(operator, {"action":"work", "argv":["/usr/bin/true"]})
    coordinator.close()
    assert gate.status()["drained"] and not manager.stops()
    assert subject.active is not None


@pytest.mark.parametrize("value", [False, True, 0, "ok", {}, []])
def test_non_none_finalizer_result_retains_lease(fleet, value):
    coordinator, gate, host, _identities, _peer, operator = fleet
    coordinator.dispatch(operator, {"action":"work", "argv":["/usr/bin/true"]})
    host.work.alive = False
    host.finish_work = lambda identity: value
    with pytest.raises(FleetUnavailable): coordinator.poll()
    assert coordinator.fatal and gate.status()["leased"] and not host.work.closed


@pytest.mark.parametrize("fault", ["invocation", "pid", "start", "argv", "missing"])
def test_original_work_record_cannot_be_replaced_between_polls(controller, fault):
    subject, manager = controller
    lifetime = subject.launch(["/usr/bin/true"])
    manager.terminal()
    if fault == "invocation": manager.row["InvocationID"] = "b" * 32
    elif fault == "pid": manager.row["ExecMainPID"] = "124"
    elif fault == "start": manager.row["ExecMainStartTimestampMonotonic"] = "101"
    elif fault == "argv": lifetime.argv = ("/usr/bin/false",)
    else: manager.row = missing_fields()
    with pytest.raises(FleetUnavailable): subject.finish(lifetime)
    assert not manager.stops()


@pytest.mark.parametrize("fault", ["rpc", "retained", "replacement", "late_residue"])
def test_stop_failure_never_finishes_or_forgets_the_original_attempt(controller, monkeypatch, fault):
    subject, manager = controller
    lifetime = subject.launch(["/usr/bin/true"])
    manager.terminal()
    original = manager.tool
    def stop(name, argv):
        result = original(name, argv)
        if "stop" in argv:
            if fault == "rpc": raise FleetUnavailable("lost stop response")
            if fault in {"retained", "replacement"}:
                manager.row = live_fields(subject.policy, terminal=True)
                if fault == "replacement": manager.row["InvocationID"] = "b" * 32
            else:
                def busy(*args, **kwargs): raise FleetBusy("late account residue")
                monkeypatch.setattr(work.account, "require_account_baseline", busy)
        return result
    monkeypatch.setattr(subject, "_tool", stop)
    with pytest.raises(FleetBusy if fault == "late_residue" else FleetUnavailable): subject.finish(lifetime)
    assert not lifetime.finished and not lifetime.closed and subject.active is lifetime


def test_late_population_snapshot_cannot_release_lifetime(controller, monkeypatch):
    subject, manager = controller
    lifetime = subject.launch(["/usr/bin/true"])
    manager.terminal()
    terminal = subject._state(manager.args)
    running = replace(terminal, substate="running")
    states = iter([terminal, running])
    monkeypatch.setattr(subject, "_state", lambda args: next(states))
    assert lifetime.is_alive()


@pytest.mark.parametrize("fault", ["success", "query", "before_digest", "after_digest", "late_context"])
def test_manager_rpc_uses_held_pinned_tools_and_rechecks_context(controller, monkeypatch, fault):
    subject, _manager = controller
    seen = []
    @contextmanager
    def anchored(path, kind):
        assert path == "/usr/bin/systemctl" and kind == "file"
        fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
        try:
            seen.append(("open", fd))
            yield fd
        finally:
            os.close(fd)
            seen.append(("close", fd))
    def binary(fd, pin, budget):
        seen.append(("digest", pin))
        assert pin == subject.policy.systemctl_sha256
        os.fstat(fd)
        count = sum(event == "digest" for event, _ in seen)
        if fault == ("before_digest" if count == 1 else "after_digest"):
            raise FleetUnavailable("pin mismatch")
    def query(fd, argv, budget, limit):
        seen.append(("query", argv))
        assert limit == 65536
        if fault == "query": raise OSError("RPC unavailable")
        if fault == "late_context": subject.policy = replace(subject.policy)
        return b"fixed receipt"
    monkeypatch.setattr(work.protected, "_anchored", anchored)
    monkeypatch.setattr(work.queries, "_binary", binary)
    monkeypatch.setattr(work.queries, "_query", query)
    argv = ("/usr/bin/systemctl", "--version")
    if fault == "success": assert work.WorkController._tool(subject, "ctl", argv) == b"fixed receipt"
    else:
        with pytest.raises(FleetUnavailable): work.WorkController._tool(subject, "ctl", argv)
    assert seen[-1][0] == "close"
    fd = seen[0][1]
    with pytest.raises(OSError): os.fstat(fd)
    if fault == "before_digest": assert not any(event == "query" for event, _ in seen)


@pytest.mark.parametrize("fault", ["accepted_seams", "uid", "gid", "scope", "groups", "caps", "privs", "missing_groups"])
def test_owned_native_process_pidfd_and_credentials_observation(controller, monkeypatch, fault):
    """Real ordinary-user child/proc/pidfd; scope and unit-enforced cap/NNP state injected."""
    subject, _manager = controller
    child = subprocess.Popen(["/usr/bin/sleep", "60"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    original_read = work.identity._read_at
    try:
        subject.policy = replace(subject.policy, uid=os.getuid(), gid=os.getgid())
        def within(root, cgroup):
            assert root.endswith(work.UNIT)
            assert cgroup == work.identity.LinuxIdentityProbe().process(child.pid).cgroup
            return fault != "scope"
        monkeypatch.setattr(work.subtree, "_within", within)
        def status(fd, name):
            raw = original_read(fd, name)
            if name != "status": return raw
            rows = []
            for line in raw.splitlines():
                key = line.partition(":")[0]
                if key == "Groups":
                    if fault == "missing_groups": continue
                    line = "Groups:\t" + ("99999" if fault == "groups" else str(os.getgid()))
                elif key in {"CapInh", "CapPrm", "CapEff", "CapBnd", "CapAmb"}:
                    line = key + ":\t" + ("0" * 15 + "1" if fault == "caps" else "0" * 16)
                elif key == "NoNewPrivs": line = "NoNewPrivs:\t" + ("0" if fault == "privs" else "1")
                rows.append(line)
            return "\n".join(rows) + "\n"
        monkeypatch.setattr(work.identity, "_read_at", status)
        if fault == "uid": subject.policy = replace(subject.policy, uid=os.getuid() + 1)
        if fault == "gid": subject.policy = replace(subject.policy, gid=os.getgid() + 1)
        state = work.WorkState("a" * 32, "active", "running", child.pid, child.pid, 0, 0, 100, 0)
        before = set(os.listdir("/proc/self/fd"))
        if fault == "accepted_seams": _native_live_process(subject, state)
        else:
            with pytest.raises(FleetUnavailable): _native_live_process(subject, state)
        assert set(os.listdir("/proc/self/fd")) == before
        assert child.poll() is None  # Observer never signals its target.
    finally:
        child.terminate()  # Only the child created by this test.
        child.wait(timeout=5)


@pytest.mark.parametrize("malformed", [False, True])
def test_generated_fixed_unit_passes_native_syntax_check_without_loading(tmp_path, malformed):
    executable = shutil.which("systemd-analyze")
    if not executable: pytest.skip("systemd-analyze unavailable")
    command = work.launch_command(profile(), ["/usr/bin/true"])
    properties = [arg.removeprefix("--property=") for arg in command if arg.startswith("--property=")]
    if malformed: properties.append("MemoryMax=not-a-size")
    # This checks directive syntax, not the author's unrelated service graph.
    # Preserve normal default dependencies with explicit synthetic target stubs.
    for name in ("sysinit.target", "basic.target", "shutdown.target"):
        (tmp_path / name).write_text("[Unit]\nDescription=syntax fixture\nDefaultDependencies=no\n")
    path = tmp_path / work.UNIT
    path.write_text("[Unit]\nDescription=c-models syntax-only work fixture\n[Service]\n" +
        "\n".join(properties) + "\nSlice=compute-work.slice\nExecStart=:/usr/bin/true\n")
    result = subprocess.run([executable, "verify", "--man=no", "--generators=no", "--recursive-errors=yes", str(path)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=10,
        env={"PATH":"/usr/bin:/bin", "LC_ALL":"C", "SYSTEMD_UNIT_PATH": str(tmp_path)}, check=False)
    if malformed:
        assert result.returncode != 0
        assert work.UNIT in result.stderr and "not-a-size" in result.stderr
    else:
        assert result.returncode == 0, result.stderr
        assert result.stderr == ""


def test_native_read_only_unit_query_retains_all_empty_array_properties(controller, monkeypatch):
    """Read system manager properties only; no service start, stop or load trial."""
    subject, _manager = controller
    if not os.path.isdir("/run/systemd/system"): pytest.skip("no local system manager")
    def query(name, argv):
        assert name == "ctl" and "show" in argv and "--all" in argv
        result = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            timeout=5, check=False, env={"PATH":"/usr/bin:/bin", "LC_ALL":"C"})
        assert result.returncode == 0, result.stderr
        return result.stdout
    monkeypatch.setattr(subject, "_tool", query)
    row = subject._row()
    assert set(row) == work._FIELDS
    if row["LoadState"] == "not-found": assert work._missing(row)


@pytest.mark.parametrize("name", list(work._TYPED_EMPTY))
@pytest.mark.parametrize("fault", ["missing", "nonempty", "type", "duplicate"])
def test_auxiliary_commands_and_environment_files_require_typed_empty_arrays(name, fault):
    args = ("/usr/bin/true",)
    raw = execution_reply(live_fields(profile()), args)
    assert work._executions(raw, args) == (100, 0, 123, 0, 0)
    lines = raw.splitlines()
    index = list(work._TYPED_EMPTY).index(name) + 1
    value = json.loads(lines[index])
    if fault == "missing": lines.pop(index)
    else:
        if fault == "nonempty": value["data"] = [["/usr/bin/false"]]
        elif fault == "type": value["type"] = "s"
        lines[index] = json.dumps(value).encode()
        if fault == "duplicate": lines[index] = lines[index].replace(b'{', b'{"data":[],', 1)
    with pytest.raises(FleetUnavailable): work._executions(b"\n".join(lines), args)


def test_missing_work_finalizer_is_rejected_before_coordinator_start(fleet):
    coordinator, _gate, host, _identities, _peer, _operator = fleet
    host.finish_work = None
    with pytest.raises(FleetUnavailable, match="finish_work"):
        FleetCoordinator(coordinator.gate, list(coordinator.roles.values()), host, owner_uid=os.getuid())


@pytest.mark.parametrize("method", ["drain_admission", "resume_admission"])
def test_missing_operator_transaction_adapter_is_rejected_before_start(fleet, method):
    coordinator, _gate, host, _identities, _peer, _operator = fleet
    setattr(host, method, None)
    with pytest.raises(FleetUnavailable, match=method):
        FleetCoordinator(coordinator.gate, list(coordinator.roles.values()), host, owner_uid=os.getuid())


@pytest.mark.parametrize("method", ["require_withdrawn", "withdraw", "restore"])
def test_work_adapter_requires_all_label_transaction_methods(controller, method):
    subject, _manager = controller
    labels = InjectedLabels()
    setattr(labels, method, None)
    with pytest.raises(FleetUnavailable): work.WorkReadiness(subject, labels)


def test_readiness_requires_explicit_labels_and_original_lifetime(controller):
    subject, _manager = controller
    absent: Any = None  # Intentional protocol-negative input.
    with pytest.raises(FleetUnavailable): work.WorkReadiness(subject, absent)
    adapter = work.WorkReadiness(subject, InjectedLabels())
    unrelated: Any = SimpleNamespace(pid=1)
    for callback in (adapter.after_work, adapter.finish_work):
        with pytest.raises(FleetUnavailable): callback(unrelated)
