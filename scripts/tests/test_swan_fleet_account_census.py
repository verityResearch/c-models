"""Account-wide reconciliation must not overlook escaped/reparented tasks."""

from dataclasses import replace
import os
from pathlib import Path
import sys

import pytest

import swan_fleet_account_census as module
from swan_fleet_gate import FleetBusy, FleetUnavailable
from swan_fleet_identity import ExecutableIdentity, ProcessIdentity


pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux procfs account census")
UID = 1234
CONTEXT = ("00000000-a278-42f7-8da0-34d92e3aebcc", (4, 11), (4, 12))
EXE = ExecutableIdentity("/opt/runner/bin/Runner.Listener", 1, 100, 4096, 5, 6)
EXPECTED = ProcessIdentity(10, 1, 1000, (UID,) * 4, (4000,) * 4,
                           "/runner.service", EXE)
_native_validate_proc = module._validate_proc


def task(pid=10, tid=None, **changes):
    return replace(module.TaskIdentity(pid, tid or pid, 1000, 1000, 1, "S",
        (UID,) * 4, (4000,) * 4, "/runner.service"), **changes)


class Probe:
    def __init__(self):
        self.processes = {10: EXPECTED}
        self.fds = {}
        self.dead = set()
        self.closed = []
        self.next_fd = 40

    def open_pidfd(self, pid):
        self.next_fd += 1
        self.fds[self.next_fd] = pid
        return self.next_fd

    def pidfd_pid(self, fd):
        return self.fds[fd]

    def pidfd_alive(self, fd):
        return self.fds[fd] not in self.dead

    def pidfd_identity(self, fd):
        return (4, self.fds[fd] + 10000)

    def process(self, pid):
        return self.processes[pid]

    def close_pidfd(self, fd):
        self.closed.append(fd)
        del self.fds[fd]


@pytest.fixture
def census(monkeypatch):
    probe = Probe()
    tasks = [task(), task(tid=11)]
    monkeypatch.setattr(module, "census_account", lambda uid:
        module.AccountCensus(uid, CONTEXT, tuple(tasks)))
    return tasks, probe


def test_exact_baseline_with_threads_passes_and_closes_only_owned_fds(census):
    _, probe = census
    probe.fds[7] = 77
    module.require_account_baseline(UID, (EXPECTED,), expected_context=CONTEXT, probe=probe)
    assert probe.fds == {7: 77}
    assert probe.closed


@pytest.mark.parametrize("extra", [task(20, ppid=1), task(20, cgroup="/elsewhere"),
    task(20, state="Z"), task(20, uids=(0, 0, UID, 0))])
def test_survivors_never_become_baseline(census, extra):
    tasks, probe = census
    tasks.append(extra)
    with pytest.raises(FleetBusy):
        module.require_account_baseline(UID, (EXPECTED,), expected_context=CONTEXT, probe=probe)
    assert not probe.fds


@pytest.mark.parametrize("change", [dict(leader_starttime=999), dict(cgroup="/escaped"),
    dict(uids=(UID, 0, UID, UID)), dict(gids=(4000, 0, 4000, 4000)), dict(state="Z")])
def test_thread_identity_must_match_expected_leader(census, change):
    tasks, probe = census
    tasks[1] = replace(tasks[1], **change)
    with pytest.raises((FleetBusy, FleetUnavailable)):
        module.require_account_baseline(UID, (EXPECTED,), expected_context=CONTEXT, probe=probe)
    assert not probe.fds


def test_expected_process_must_be_present_in_both_censuses(census, monkeypatch):
    _, probe = census
    results = iter([module.AccountCensus(UID, CONTEXT, (task(),)),
                    module.AccountCensus(UID, CONTEXT, ())])
    monkeypatch.setattr(module, "census_account", lambda uid: next(results))
    with pytest.raises(FleetUnavailable):
        module.require_account_baseline(UID, (EXPECTED,), expected_context=CONTEXT, probe=probe)
    assert not probe.fds


def test_changed_process_or_namespace_never_reconciles(census, monkeypatch):
    tasks, probe = census

    def changed(uid):
        probe.processes[10] = replace(EXPECTED, starttime=2000)
        return module.AccountCensus(uid, CONTEXT, tuple(tasks))

    monkeypatch.setattr(module, "census_account", changed)
    with pytest.raises(FleetUnavailable):
        module.require_account_baseline(UID, (EXPECTED,), expected_context=CONTEXT, probe=probe)
    assert not probe.fds


@pytest.mark.parametrize("uid", [True, 0, -1, 2**32, "1234", None])
def test_invalid_uid_rejected_before_observation(census, monkeypatch, uid):
    monkeypatch.setattr(module, "census_account", lambda uid: pytest.fail("invalid UID observed"))
    with pytest.raises(FleetUnavailable):
        module.require_account_baseline(uid, (), expected_context=CONTEXT, probe=census[1])


def _stat_text(pid, start=1000, state="S", ppid=1):
    return f"{pid} (spaces ) in comm) {state} {ppid} " + "0 " * 17 + f"{start} 0\n"


def _thread(root, pid, tid, *, uids=(UID,) * 4, gids=(4000,) * 4, state="S"):
    directory = root / str(pid) / "task" / str(tid)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "stat").write_text(_stat_text(tid, state=state))
    (directory / "status").write_text(f"Tgid:\t{pid}\nPid:\t{tid}\nUid:\t" +
        " ".join(map(str, uids)) + "\nGid:\t" + " ".join(map(str, gids)) + "\n")
    (directory / "cgroup").write_text("0::/runner.service\n")
    (root / str(pid) / "stat").write_text(_stat_text(pid, state=state))
    return directory


@pytest.fixture
def proc_tree(tmp_path, monkeypatch):
    root = tmp_path / "proc"
    root.mkdir()
    probe = Probe()
    monkeypatch.setattr(module, "_PROC", root)
    monkeypatch.setattr(module, "_validate_proc", lambda fd: CONTEXT)
    monkeypatch.setattr(module, "_mount_id", lambda fd: 7)
    monkeypatch.setattr(module, "LinuxIdentityProbe", lambda: probe)
    _thread(root, 10, 10)
    return root, probe


def test_real_descriptor_census_parses_awkward_comm(proc_tree):
    root, probe = proc_tree
    _thread(root, 10, 11)
    result = module.census_account(UID)
    assert [(item.tgid, item.tid) for item in result.tasks] == [(10, 10), (10, 11)]
    assert result.context == CONTEXT
    assert not probe.fds


def test_thread_only_uid_and_saved_uid_cannot_hide(proc_tree):
    root, _ = proc_tree
    _thread(root, 10, 10, uids=(99,) * 4)
    _thread(root, 10, 11, uids=(99, 99, UID, 99))
    result = module.census_account(UID)
    assert {item.tid for item in result.tasks} == {10, 11}
    assert result.tasks[0].uids == (99,) * 4


def test_unrelated_account_is_not_mistaken_for_target(proc_tree):
    root, _ = proc_tree
    _thread(root, 10, 10, uids=(99,) * 4)
    assert not module.census_account(UID).tasks


def test_zombies_are_retained_not_dropped(proc_tree):
    root, _ = proc_tree
    _thread(root, 10, 10, state="Z")
    assert module.census_account(UID).tasks[0].state == "Z"


@pytest.mark.parametrize("name,payload", [("status", "Uid: 1234 1234\n"),
    ("status", "Tgid: 10\nPid: 11\nUid: 1234 1234 1234 1234\nGid: 4000 4000 4000 4000\n"),
    ("cgroup", "1:cpu:/runner\n"), ("stat", "10 (broken\n"), ("status", "x" * 65537)])
def test_malformed_kernel_fields_refuse_partial_results(proc_tree, name, payload):
    root, probe = proc_tree
    (root / "10/task/10" / name).write_text(payload)
    with pytest.raises(FleetUnavailable):
        module.census_account(UID)
    assert not probe.fds


def test_live_unreadable_thread_is_unknown(proc_tree):
    root, probe = proc_tree
    (root / "10/task/10/status").unlink()
    with pytest.raises(FleetUnavailable):
        module.census_account(UID)
    assert not probe.fds


def test_dead_process_disappearance_is_not_a_live_survivor(proc_tree):
    root, probe = proc_tree
    (root / "10/task/10/status").unlink()
    probe.dead.add(10)
    assert not module.census_account(UID).tasks
    assert not probe.fds


def test_thread_and_byte_bounds_deny_without_partial_census(proc_tree, monkeypatch):
    monkeypatch.setattr(module, "_MAX_TASKS", 0)
    with pytest.raises(FleetUnavailable):
        module.census_account(UID)
    assert not proc_tree[1].fds


def test_baseline_requires_the_previously_authenticated_context(census):
    with pytest.raises(FleetUnavailable):
        module.require_account_baseline(UID, (EXPECTED,),
            expected_context=("00000000-f54c-4be2-8173-f293971b7609", *CONTEXT[1:]),
            probe=census[1])


@pytest.mark.parametrize("field", ["_MAX_BYTES", "_MAX_PROCESSES"])
def test_total_work_bounds_fail_closed(proc_tree, monkeypatch, field):
    monkeypatch.setattr(module, field, 0)
    with pytest.raises(FleetUnavailable):
        module.census_account(UID)
    assert not proc_tree[1].fds


def test_dead_leader_with_no_thread_entries_still_reports_zombie(proc_tree):
    root, probe = proc_tree
    directory = root / "10"
    thread = directory / "task/10"
    for name in ("stat", "status", "cgroup"):
        (directory / name).write_bytes((thread / name).read_bytes())
    (directory / "stat").write_text(_stat_text(10, state="Z"))
    thread.rename(directory / "retained-test-thread")
    probe.dead.add(10)
    result = module.census_account(UID)
    assert len(result.tasks) == 1
    assert result.tasks[0].state == "Z"


def test_unrelated_early_boot_process_with_zero_ticks_is_valid(proc_tree):
    root, _ = proc_tree
    directory = _thread(root, 20, 20, uids=(0,) * 4)
    (directory / "stat").write_text(_stat_text(20, start=0))
    (root / "20/stat").write_text(_stat_text(20, start=0))
    assert {item.tgid for item in module.census_account(UID).tasks} == {10}


@pytest.mark.parametrize("expected", [(EXPECTED, EXPECTED), (replace(EXPECTED, pid=True),),
    (replace(EXPECTED, starttime=True),), (replace(EXPECTED, gids=(True,) * 4),),
    (replace(EXPECTED, uids=(99,) * 4),), (None,), tuple([EXPECTED] * 65)])
def test_invalid_baseline_does_not_open_pidfds(census, expected):
    probe = census[1]
    with pytest.raises(FleetUnavailable):
        module.require_account_baseline(UID, expected, expected_context=CONTEXT, probe=probe)
    assert not probe.fds and not probe.closed


@pytest.mark.parametrize("context", [None, (), (CONTEXT[0], (True, 11), (4, 12)),
    ("00000000-b7d1-4fb3-8897-7e5ed14229ce", *CONTEXT[1:]),
    (CONTEXT[0], (4, -1), (4, 12)), (CONTEXT[0], (4, 11), [4, 12])])
def test_invalid_context_does_not_open_pidfds(census, context):
    with pytest.raises(FleetUnavailable):
        module.require_account_baseline(UID, (EXPECTED,), expected_context=context, probe=census[1])
    assert not census[1].fds and not census[1].closed


def test_explicit_empty_baseline_is_not_default_success(census):
    with pytest.raises(FleetBusy):
        module.require_account_baseline(UID, (), expected_context=CONTEXT, probe=census[1])
    census[0].clear()
    module.require_account_baseline(UID, (), expected_context=CONTEXT, probe=census[1])


def test_dead_expected_lifetime_refuses_reconciliation(census):
    census[1].dead.add(EXPECTED.pid)
    with pytest.raises(FleetUnavailable):
        module.require_account_baseline(UID, (EXPECTED,), expected_context=CONTEXT, probe=census[1])
    assert not census[1].fds


def test_baseline_close_failure_still_attempts_all_owned_closes(census):
    probe = census[1]
    second = replace(EXPECTED, pid=20, starttime=2000)
    probe.processes[20] = second
    census[0].append(task(20, leader_starttime=2000, starttime=2000))
    original = probe.close_pidfd

    def close(fd):
        original(fd)
        if fd == 42:
            raise OSError("injected close failure")

    probe.close_pidfd = close
    with pytest.raises(FleetUnavailable):
        module.require_account_baseline(UID, (EXPECTED, second), expected_context=CONTEXT, probe=probe)
    assert probe.closed == [42, 41]
    assert not probe.fds


@pytest.mark.parametrize("platform", ["darwin", "win32"])
def test_other_platforms_fail_before_probe(proc_tree, monkeypatch, platform):
    monkeypatch.setattr(module.sys, "platform", platform)
    with pytest.raises(FleetUnavailable):
        module.census_account(UID)
    with pytest.raises(FleetUnavailable):
        module.require_account_baseline(UID, (), expected_context=CONTEXT, probe=proc_tree[1])
    assert not proc_tree[1].fds


@pytest.mark.parametrize("name", ["stat", "status", "cgroup"])
def test_task_file_link_is_not_followed(proc_tree, name):
    file = proc_tree[0] / "10/task/10" / name
    saved = file.with_name(name + ".saved")
    file.rename(saved)
    file.symlink_to(saved)
    with pytest.raises(FleetUnavailable):
        module.census_account(UID)
    assert not proc_tree[1].fds


def test_observation_deadline_refuses_even_an_empty_account(proc_tree, monkeypatch):
    ticks = iter([0, 6])
    monkeypatch.setattr(module.time, "monotonic", lambda: next(ticks))
    with pytest.raises(FleetUnavailable, match="bound"):
        module.census_account(UID)
    assert not proc_tree[1].fds


@pytest.mark.parametrize("mutation", ["valid", "legacy", "hidden", "subset", "pidns",
    "mount-root", "duplicate", "pid-overmount", "boot-overmount", "unrelated-binfmt"])
def test_procfs_visibility_contract(proc_tree, mutation):
    root, _ = proc_tree
    (root / "thread-self/ns").mkdir(parents=True)
    (root / "thread-self/ns/mnt").touch()
    (root / "thread-self/ns/pid").touch()
    (root / "sys/kernel/random").mkdir(parents=True)
    (root / "sys/kernel/random/boot_id").write_text(CONTEXT[0] + "\n")
    device = root.stat().st_dev
    row = ["7", "1", f"{os.major(device)}:{os.minor(device)}", "/", str(root),
           "rw", "-", "proc", "proc", "rw"]
    if mutation == "legacy":
        row[7] = "tmpfs"
    elif mutation in {"hidden", "subset", "pidns"}:
        row[-1] += "," + {"hidden": "hidepid=2", "subset": "subset=pid", "pidns": "pidns=foo"}[mutation]
    elif mutation == "mount-root":
        row[3] = "/10"
    raw = " ".join(row) + "\n"
    if mutation == "duplicate":
        raw *= 2
    if mutation in {"pid-overmount", "boot-overmount", "unrelated-binfmt"}:
        path = {"pid-overmount": "10/task", "boot-overmount": "sys/kernel/random",
                "unrelated-binfmt": "sys/fs/binfmt_misc"}[mutation]
        raw += f"8 7 99:99 / {root / path} rw - tmpfs tmpfs rw\n"
    (root / "thread-self/mountinfo").write_text(raw)
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        if mutation in {"valid", "unrelated-binfmt"}:
            assert _native_validate_proc(fd)[0] == CONTEXT[0]
        else:
            with pytest.raises(FleetUnavailable):
                _native_validate_proc(fd)
    finally:
        os.close(fd)


def test_initial_census_rejects_duplicate_process_directory(proc_tree, monkeypatch):
    original = module._numbers
    root_inode = proc_tree[0].stat().st_ino

    def duplicate(fd, budget):
        if os.fstat(fd).st_ino == root_inode:
            yield 10
            yield 10
        else:
            yield from original(fd, budget)

    monkeypatch.setattr(module, "_numbers", duplicate)
    with pytest.raises(FleetUnavailable):
        module.census_account(UID)


def test_initial_census_rejects_duplicate_thread_directory(proc_tree, monkeypatch):
    original = module._numbers
    task_inode = (proc_tree[0] / "10/task").stat().st_ino
    calls = 0

    def duplicate(fd, budget):
        nonlocal calls
        if os.fstat(fd).st_ino == task_inode:
            calls += 1
            yield 10
            if calls == 1:
                yield 10
        else:
            yield from original(fd, budget)

    monkeypatch.setattr(module, "_numbers", duplicate)
    with pytest.raises(FleetUnavailable):
        module.census_account(UID)
