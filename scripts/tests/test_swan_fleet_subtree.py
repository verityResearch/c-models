"""Role-subtree reconciliation never learns an allowed baseline from a census."""

from contextlib import ExitStack
from dataclasses import replace
import os
import select
import subprocess
import sys
from types import SimpleNamespace
from typing import cast

import pytest

from test_swan_fleet_coordinator import InjectedDefaultDaemonGuard

import swan_fleet_account_census as account
import swan_fleet_cgroups as groups
import swan_fleet_subtree as module
from swan_fleet_gate import FleetBusy, FleetUnavailable
from swan_fleet_identity import ExecutableIdentity, IdentityProbe, LinuxIdentityProbe, ProcessIdentity
from test_swan_fleet_account_census import Probe
from test_swan_fleet_docker import native_seams, policy as docker_policy, response, sample, server
from test_swan_fleet_private_daemon import MASK, policy as private_policy
import swan_fleet_private_daemon as private


pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux procfs/cgroup guard")
ROOT = "/fleet.slice/role.slice"
CONTEXT = ("00000000-a278-42f7-8da0-34d92e3aebcc", (4, 11), (4, 12))
CGROUP_NS = (4, 13)
EXPECTED = ProcessIdentity(10, 1, 1000, (0, 0, 0, 0), (0, 0, 0, 0),
    ROOT + "/daemon.service", ExecutableIdentity("/usr/bin/dockerd", 1, 2, 3, 4, 5))


def task(pid=10, tid=None, **changes):
    return replace(account.TaskIdentity(pid, tid or pid, 1000, 1000, 1, "S",
        EXPECTED.uids, EXPECTED.gids, EXPECTED.cgroup), **changes)


def test_subtree_selection_is_uid_independent_and_slash_delimited():
    assert module._within(ROOT, ROOT)
    assert module._within(ROOT, ROOT + "/nested/root.scope")
    assert not module._within(ROOT, ROOT + "-other/daemon.service")
    assert not module._within(ROOT, "/elsewhere")


def test_shared_process_reader_selects_whole_group_by_any_thread(monkeypatch):
    # The native reader is exercised separately below; this seam tests the
    # selector passed by subtree enumeration, not privileged proc visibility.
    seen = []
    monkeypatch.setattr(account, "_numbers", lambda *args: iter((10,)))
    def process(root, pid, uid, mount, budget, probe, *, match):
        values = (task(cgroup="/elsewhere"), task(tid=11, uids=(9, 8, 7, 6)))
        seen.append((uid, [match(value) for value in values]))
        return values if any(match(value) for value in values) else ()
    monkeypatch.setattr(account, "_process", process)
    assert len(module._census(3, 4, account._Budget(), cast(IdentityProbe, object()), ROOT)) == 2
    assert seen == [(0, [False, True])]


def test_no_baseline_validation_adopts_a_current_pid():
    with pytest.raises(FleetUnavailable):
        module._baseline(ROOT, (replace(EXPECTED, cgroup="/other.slice/job"),))
    assert module._baseline(ROOT, ()) == ()


@pytest.fixture
def observed(monkeypatch):
    probe = Probe()
    probe.processes = {10: EXPECTED}
    state = SimpleNamespace(tasks=[task(), task(tid=11)], scopes=[], populated=True,
        frozen=False, context=CONTEXT, namespace=CGROUP_NS, calls=0)

    class Scope:
        def __init__(self, path):
            self.cgroup, self.closed = path, False
            self.identity = groups.ScopeIdentity(state.context[0], state.context[1], state.namespace, 7, 8, 9)
            state.scopes.append(self)

        def observe(self):
            value = groups.Population(state.populated, state.frozen)
            return groups.PopulationObservation(self.cgroup, self.identity, value, value)

        def close(self):
            self.closed = True

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    def census(*args):
        state.calls += 1
        return tuple(state.tasks)

    monkeypatch.setattr(groups, "CgroupPopulationGuard", Scope)
    monkeypatch.setattr(account, "_validate_proc", lambda fd: state.context)
    monkeypatch.setattr(groups, "_context", lambda: (state.context[0], state.context[1], state.namespace))
    monkeypatch.setattr(module, "_census", census)
    monkeypatch.setattr(module, "LinuxIdentityProbe", lambda: probe)
    state.probe = probe
    return state


def guard(stack, expected=(EXPECTED,), **kwargs):
    return module.SubtreeGuard(ROOT, expected, expected_context=CONTEXT,
        cgroup_namespace=CGROUP_NS, stack=stack, **kwargs)


def test_exact_root_baseline_threads_two_censuses_and_one_shot(observed):
    observed.probe.fds[7] = 77  # borrowed unrelated handle must survive
    with ExitStack() as stack:
        retained = guard(stack)
        assert observed.calls == 1
        assert retained.finish() is None and observed.calls == 2
        with pytest.raises(FleetUnavailable, match="consumed"):
            retained.finish()
        assert not any(scope.closed for scope in observed.scopes)
    assert all(scope.closed for scope in observed.scopes)
    assert observed.probe.fds == {7: 77}
    with pytest.raises(OSError):
        os.fstat(retained.proc)
    with pytest.raises(FleetUnavailable, match="closed"):
        retained.finish()


@pytest.mark.parametrize("extra", [task(20), task(20, ppid=1), task(20, state="Z"),
    task(20, cgroup=ROOT), task(20, uids=(1001, 1001, 1001, 1001)),
    task(20, cgroup=ROOT + "/nested/docker.scope"), task(20, uids=(0, 9, 0, 9))])
def test_every_uid_reparented_nested_or_zombie_residue_denies(observed, extra):
    observed.tasks.append(extra)
    with ExitStack() as stack, pytest.raises(FleetBusy):
        guard(stack)
    assert not observed.probe.fds and all(scope.closed for scope in observed.scopes)


@pytest.mark.parametrize("changes", [dict(uids=(0, 0, 4, 0)), dict(gids=(0, 7, 0, 0)),
    dict(cgroup="/escaped"), dict(leader_starttime=999), dict(ppid=9), dict(state="Z"),
    dict(state="X"), dict(state="x")])
def test_mixed_or_escaped_thread_never_hidden_by_matching_leader(observed, changes):
    observed.tasks[1] = replace(observed.tasks[1], **changes)
    with ExitStack() as stack, pytest.raises(FleetBusy):
        guard(stack)


@pytest.mark.parametrize("mutation", ["extra", "missing", "duplicate", "reused", "context", "scope",
    "namespace", "frozen", "empty", "pidfd", "pidfd-id", "dead", "credentials", "deadline"])
def test_second_pass_cannot_reuse_first_success(observed, mutation):
    with ExitStack() as stack:
        retained = guard(stack)
        if mutation == "extra":
            observed.tasks.append(task(20))
        elif mutation == "missing":
            observed.tasks[:] = []
        elif mutation == "duplicate":
            observed.tasks.append(observed.tasks[0])
        elif mutation == "reused":
            observed.tasks[0] = replace(observed.tasks[0], starttime=2000)
        elif mutation == "context":
            observed.context = (CONTEXT[0], (4, 99), CONTEXT[2])
        elif mutation == "scope":
            observed.scopes[0].identity = replace(observed.scopes[0].identity, inode=123)
        elif mutation == "namespace":
            observed.namespace = (4, 99)
        elif mutation == "frozen":
            observed.frozen = True
        elif mutation == "empty":
            observed.populated = False
        elif mutation == "pidfd":
            observed.probe.pidfd_pid = lambda fd: 99
        elif mutation == "pidfd-id":
            observed.probe.pidfd_identity = lambda fd: (4, 999)
        elif mutation == "dead":
            observed.probe.dead.add(10)
        elif mutation == "credentials":
            observed.probe.processes[10] = replace(EXPECTED, uids=(9, 9, 9, 9))
        else:
            retained.budget.deadline = 0
        with pytest.raises((FleetBusy, FleetUnavailable)):
            retained.finish()
        with pytest.raises(FleetUnavailable, match="consumed"):
            retained.finish()
    assert not observed.probe.fds


@pytest.mark.parametrize("populated,frozen,tasks,denied", [
    (False, False, (), False), (True, False, (), True), (False, True, (), True),
    (False, False, (task(20, state="Z"),), True)])
def test_empty_baseline_requires_kernel_population_and_no_zombies(
        observed, populated, frozen, tasks, denied):
    observed.populated, observed.frozen, observed.tasks = populated, frozen, list(tasks)
    if denied:
        with pytest.raises(FleetBusy):
            module.require_subtree_baseline(ROOT, (), expected_context=CONTEXT, cgroup_namespace=CGROUP_NS)
    else:
        assert module.require_subtree_baseline(ROOT, (), expected_context=CONTEXT,
            cgroup_namespace=CGROUP_NS) is None
        assert observed.calls == 2


@pytest.mark.parametrize("invalid", [None, [], (True,), (EXPECTED, EXPECTED),
    (replace(EXPECTED, pid=True),), (replace(EXPECTED, pid=0),),
    (replace(EXPECTED, starttime=0),), (replace(EXPECTED, ppid=-1),),
    (replace(EXPECTED, uids=(0, 0, 0, True)),), (replace(EXPECTED, gids=(0, 0, 0, 2**32 - 1)),)])
def test_invalid_baselines_denied_before_any_io(monkeypatch, invalid):
    monkeypatch.setattr(os, "open", lambda *args, **kwargs: pytest.fail("invalid baseline opened files"))
    with ExitStack() as stack, pytest.raises(FleetUnavailable):
        guard(stack, invalid)


@pytest.mark.parametrize("path", ["/", "", "//role", "/a/../b", "/a/./b", "/a/", "/a\n",
    "/" + "a" * 4096, "/" + "/".join(["a"] * 33)])
def test_ambiguous_or_unbounded_paths_denied(path):
    with pytest.raises(FleetUnavailable):
        module._baseline(path, ())


@pytest.mark.parametrize("ctx,ns", [(CONTEXT, (True, 5)), (CONTEXT, (0, 5)),
    (("not-a-boot", CONTEXT[1], CONTEXT[2]), CGROUP_NS), (None, CGROUP_NS),
    ((CONTEXT[0], (1, False), CONTEXT[2]), CGROUP_NS)])
def test_explicit_context_required(ctx, ns):
    with pytest.raises(FleetUnavailable):
        module._context(ctx, ns)


@pytest.mark.parametrize("deadline", [True, float("nan"), float("inf"), -1])
def test_bad_or_elapsed_deadline_denied_before_io(monkeypatch, deadline):
    monkeypatch.setattr(os, "open", lambda *args, **kwargs: pytest.fail("bad deadline opened files"))
    with ExitStack() as stack, pytest.raises(FleetUnavailable):
        guard(stack, deadline=deadline)


@pytest.mark.parametrize("error", [PermissionError("denied"), FileNotFoundError("gone"), ValueError("bad")])
def test_unavailable_census_never_returns_partial_success(observed, monkeypatch, error):
    def failed(*args):
        raise error
    monkeypatch.setattr(module, "_census", failed)
    with pytest.raises(FleetUnavailable):
        module.require_subtree_baseline(ROOT, (EXPECTED,), expected_context=CONTEXT, cgroup_namespace=CGROUP_NS)
    assert not observed.probe.fds and all(scope.closed for scope in observed.scopes)


@pytest.mark.parametrize("bound", ["_MAX_PROCESSES", "_MAX_TASKS", "_MAX_BYTES"])
def test_shared_budget_exhaustion_denies(observed, monkeypatch, bound):
    with ExitStack() as stack:
        retained = guard(stack)
        monkeypatch.setattr(account, bound, -1)
        with pytest.raises(FleetUnavailable, match="bound"):
            retained.finish()


def test_census_duplicate_and_count_bound(monkeypatch):
    monkeypatch.setattr(account, "_numbers", lambda *args: iter((10, 10)))
    monkeypatch.setattr(account, "_process", lambda *args, **kwargs: ())
    with pytest.raises(FleetUnavailable, match="duplicate"):
        module._census(3, 4, account._Budget(), cast(IdentityProbe, object()), ROOT)
    monkeypatch.setattr(account, "_MAX_PROCESSES", 0)
    with pytest.raises(FleetUnavailable, match="bound"):
        module._census(3, 4, account._Budget(), cast(IdentityProbe, object()), ROOT)


@pytest.fixture
def owned_child():
    code = ("import sys,threading; stop=threading.Event(); "
            "t=threading.Thread(target=stop.wait); t.start(); "
            "print('ready',flush=True); sys.stdin.readline(); stop.set(); t.join()")
    with subprocess.Popen([sys.executable, "-I", "-c", code], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as child:
        assert child.stdout is not None and child.stdin is not None
        try:
            assert select.select([child.stdout], [], [], 5)[0]
            assert child.stdout.readline() == "ready\n"
            yield child
        finally:
            if child.poll() is None:
                child.stdin.write("stop\n")
                child.stdin.flush()
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()  # only this test's newly created child
                    child.wait(timeout=5)


@pytest.mark.parametrize("exit_before_finish", [False, True])
def test_native_owned_group_and_scope_with_explicit_enumeration_seam(
        owned_child, monkeypatch, exit_before_finish):
    # Real procfs, original pidfds, credentials, threads, cgroup and cleanup.
    # Restrict only global enumeration to our child: this is NOT a complete
    # privileged host/service acceptance fixture or production enrollment.
    original = LinuxIdentityProbe().process(owned_child.pid)
    boot, mount_ns, cgroup_ns = groups._context()
    pid_ns = os.stat("/proc/thread-self/ns/pid")
    context = (boot, mount_ns, (pid_ns.st_dev, pid_ns.st_ino))
    samples = []
    def owned_census(proc, mount, budget, probe, root):
        values = account._process(proc, original.pid, 0, mount, budget, probe,
            match=lambda task: module._within(root, task.cgroup))
        samples.append(values)
        return values
    monkeypatch.setattr(module, "_census", owned_census)
    with ExitStack() as stack:
        retained = module.SubtreeGuard(original.cgroup, (original,), expected_context=context,
            cgroup_namespace=cgroup_ns, stack=stack)
        if exit_before_finish:
            owned_child.stdin.write("stop\n")
            owned_child.stdin.flush()
            owned_child.wait(timeout=5)
            with pytest.raises(FleetUnavailable):
                retained.finish()
        else:
            assert retained.finish() is None
            assert len(samples) == 2 and all(len(values) >= 2 for values in samples)
        descriptors = [retained.proc, *(fd for fd, _, _ in retained.held)]
        assert all(not os.get_inheritable(fd) for fd in descriptors)
    for fd in descriptors:
        with pytest.raises(OSError):
            os.fstat(fd)


def test_native_existing_scope_refuses_empty_baseline(owned_child):
    original = LinuxIdentityProbe().process(owned_child.pid)
    boot, mount_ns, cgroup_ns = groups._context()
    pid_ns = os.stat("/proc/thread-self/ns/pid")
    with pytest.raises(FleetBusy):
        module.require_subtree_baseline(original.cgroup, (),
            expected_context=(boot, mount_ns, (pid_ns.st_dev, pid_ns.st_ino)), cgroup_namespace=cgroup_ns)


def test_native_any_matching_thread_retains_whole_group(owned_child):
    with ExitStack() as stack:
        proc = os.open("/proc", account._FLAGS | os.O_DIRECTORY)
        stack.callback(os.close, proc)
        account._validate_proc(proc)
        tasks = account._process(proc, owned_child.pid, 0, groups._mount_id(proc),
            account._Budget(), LinuxIdentityProbe(), match=lambda task: task.tid != task.tgid)
        assert len(tasks) >= 2 and any(task.tid == task.tgid for task in tasks)
        assert {task.tgid for task in tasks} == {owned_child.pid}


@pytest.mark.parametrize("failure", ["none", "early", "late", "non-none", "deadline"])
@pytest.mark.parametrize("with_runner", [False, True])
def test_private_observer_requires_concrete_subtree_with_original_daemon_pair(
        tmp_path, observed, native_seams, monkeypatch, failure, with_runner):
    # Actual API connections/peer pidfds and concrete subtree composition;
    # root/service metadata, global proc census and protected scope are seams.
    p = private_policy()
    observed.context, observed.namespace = p.host_context, p.cgroup_namespace
    runner = replace(EXPECTED, pid=103, uids=(1001, 1001, 1001, 1001),
        gids=(1001, 1001, 1001, 1001), cgroup=p.cgroup_parent + "/listener.service")
    expected_runner = (runner,) if with_runner else ()
    checks = []

    def as_task(record):
        return account.TaskIdentity(record.pid, record.pid, record.starttime, record.starttime,
            record.ppid, "S", record.uids, record.gids, record.cgroup)

    class Private:
        def __init__(self, policy, session, stack):
            self.parent = session.identity.original[0]
            self.child = replace(self.parent, pid=102, ppid=self.parent.pid)
            self.views = [SimpleNamespace(namespace=(5, 99))]
            self.original_mounts = private._mask(MASK.encode())
            self.runtime = SimpleNamespace(result=lambda: private.Census((), (), ()))
            records = (self.parent, self.child, *expected_runner)
            observed.tasks = [as_task(record) for record in records]
            observed.probe.processes = {record.pid: record for record in records}
            self.session = session
            if failure == "early":
                observed.tasks.append(task(20, cgroup=policy.cgroup_parent + "/leftover.scope"))

        def check(self):
            checks.append(observed.calls)
            assert len(self.session.identity.peers) == 8
            for peer in self.session.identity.peers:
                os.fstat(peer.pidfd)
            if failure == "late":
                observed.tasks.append(task(20, cgroup=p.cgroup_parent + "/orphan.scope"))
            elif failure == "deadline":
                # This guard must inherit the API deadline, not obtain another
                # five seconds after the private check consumed the first one.
                monkeypatch.setattr(account.time, "monotonic", lambda: self.session.deadline + 1)

    monkeypatch.setattr(private, "_PrivateGuard", Private)
    monkeypatch.setattr(private, "PlacementGuard", lambda *args: SimpleNamespace(finish=lambda: ()))
    if failure == "non-none":
        monkeypatch.setattr(module.SubtreeGuard, "finish", lambda self: False)
    count = 1 if failure == "early" else 2
    with server(tmp_path, [response(value) for value in sample() * count]) as (path, requests):
        p = replace(p, docker=docker_policy(path))
        if failure == "none":
            result = private.observe_private_daemon(p, role_baseline=expected_runner)
            assert result.docker.containers == ()
            assert result.authority == "private_config_mount_observation_not_readiness"
            assert observed.calls == 2 and checks == [1, 2]
        else:
            with pytest.raises((FleetBusy, FleetUnavailable)):
                private.observe_private_daemon(p, role_baseline=expected_runner)
        assert len(requests) == 4 * count
    assert all(scope.closed for scope in observed.scopes) and not observed.probe.fds
    for peer in native_seams[1]:
        with pytest.raises(OSError):
            os.fstat(peer.pidfd)


def test_private_baseline_validation_precedes_connection(monkeypatch):
    monkeypatch.setattr(private, "_DaemonSession", lambda *args: pytest.fail("invalid baseline connected"))
    with pytest.raises(FleetUnavailable):
        private.observe_private_daemon(private_policy(), role_baseline=(EXPECTED,))


@pytest.mark.parametrize("terminal", ["empty", "unknown"])
def test_real_gate_keeps_lease_for_residue_after_leader_exit(tmp_path, observed, terminal):
    from swan_fleet_coordinator import FleetCoordinator, Peer, Readiness, ResourceReadiness
    from test_swan_fleet_coordinator import InjectedHostActivityGuard
    from swan_fleet_gate import FleetGate

    root = tmp_path / "gate"
    FleetGate.initialize(root, owner_uid=os.getuid())
    lifetime = SimpleNamespace(alive=True, closed=False)
    lifetime.is_alive = lambda: lifetime.alive
    lifetime.close = lambda: setattr(lifetime, "closed", True)

    def reconcile(*args):
        return module.require_subtree_baseline(ROOT, (EXPECTED,),
            expected_context=CONTEXT, cgroup_namespace=CGROUP_NS)

    def launch(argv):
        observed.tasks.append(task(20))
        return lifetime

    readiness = SimpleNamespace(startup=reconcile, before_work=reconcile,
        after_work=reconcile, before_resume=reconcile, before_ci=reconcile,
        after_ci=reconcile, launch_work=launch, finish_work=lambda worker: None,
        drain_admission=lambda owner: None,  # Explicit label API seam; no native unit.
        resume_admission=lambda owner: owner.gate.resume(lambda: owner._idle_ready(reconcile)))
    with FleetGate(root, owner_uid=os.getuid()) as gate:
        coordinator = FleetCoordinator(gate, [], cast(Readiness, readiness), owner_uid=os.getuid(),
            resource_guard=cast(ResourceReadiness, SimpleNamespace(require_roles=lambda roles: None)),
            host_activity_guard=InjectedHostActivityGuard(), default_daemon_guard=InjectedDefaultDaemonGuard())
        try:
            coordinator.dispatch(Peer(os.getpid(), os.getuid(), os.getgid(), -1),
                {"action": "work", "argv": ["owned-synthetic-fixture"]})
            lifetime.alive = False
            coordinator.poll()
            assert gate.status()["leased"] and not lifetime.closed
            if terminal == "empty":
                observed.tasks.pop()  # synthetic process evidence only
                coordinator.poll()
                assert not gate.status()["leased"] and lifetime.closed
            else:
                observed.context = (CONTEXT[0], (4, 99), CONTEXT[2])
                with pytest.raises(FleetUnavailable):
                    coordinator.poll()
                assert gate.status()["leased"] and gate.status()["drained"]
                assert coordinator.fatal is not None and not lifetime.closed
        finally:
            coordinator.close()
