"""Real descriptor/file tests with explicit kernel ownership/topology seams."""

from dataclasses import replace
import os
import sys
from typing import Any

import pytest

import swan_fleet_cgroups as groups
import swan_fleet_resources as resources
from swan_fleet_gate import FleetUnavailable
from swan_fleet_identity import RoleIdentity
from test_swan_fleet_cgroups import scope  # noqa: F401

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux fleet resource contract")
CONTEXT = ("00000000-b2fe-47ec-88c2-6fbf9bbafc56", (1, 2), (1, 3))


def plan():
    def budget(name, path, cpus, quota, memory, pids):
        return resources.Budget(name, path, cpus, quota, 100000, memory, 0, pids)
    return resources.ResourcePolicy(
        CONTEXT, (0, 1, 2, 3), ((0, 2), (1, 3)), 10000, 1000,
        budget("control", "/control.slice", (1, 3), 200000, 1000, 100),
        budget("compute", "/compute.slice", (0, 2), 200000, 8000, 800),
        (budget("a", "/compute.slice/a.slice", (0, 2), 100000, 4000, 400),
         budget("b", "/compute.slice/b.slice", (0, 2), 100000, 4000, 400)))


def values(budget):
    return {"cpu.max": f"{budget.quota_us} {budget.period_us}\n".encode(),
            "cpu.max.burst": b"0\n", "memory.max": f"{budget.memory_bytes}\n".encode(),
            "memory.swap.max": f"{budget.swap_bytes}\n".encode(),
            "pids.max": f"{budget.pids}\n".encode(),
            "cpuset.cpus.effective": (",".join(map(str, budget.cpus)) + "\n").encode()}


def configured_roles(policy):
    return tuple(RoleIdentity(b.name, 2001 + i, f"runner-{b.name}.service",
        f"{b.cgroup}/runner-{b.name}.service", f"/opt/runner-{b.name}/bin/Runner.Worker", "a" * 64)
        for i, b in enumerate(policy.roles))


@pytest.fixture
def fleet_resources(scope, monkeypatch):
    policy = plan()
    monkeypatch.setattr(groups, "_context", lambda: CONTEXT)
    host = resources.HostResources(policy.online_cpus, policy.siblings, policy.memory_bytes)
    monkeypatch.setattr(resources, "host_resources", lambda: host)
    for budget in (policy.control, policy.aggregate, *policy.roles):
        root = groups._ROOT / budget.cgroup.lstrip("/")
        root.mkdir(parents=True, exist_ok=True)
        root.chmod(0o755)
        for name, raw in {"cgroup.type": b"domain\n", "cgroup.events": b"populated 0\nfrozen 0\n",
                          **values(budget)}.items():
            (root / name).write_bytes(raw)
            (root / name).chmod(0o644)
    return policy


def test_exact_actual_resources_are_frozen_observations_not_admission(fleet_resources):
    with resources.FleetResourceGuard(fleet_resources) as guard:
        observed = guard.observe()
        assert observed.authority == "resource_observation_not_readiness"
        assert tuple(name for name, _ in observed.scopes) == ("control", "compute", "a", "b")
        guard.require()


@pytest.mark.parametrize("name,raw", [("memory.max", b"max\n"), ("memory.max", b"4001\n"),
    ("memory.swap.max", b"1\n"), ("pids.max", b"max\n"), ("pids.max", b"401\n"),
    ("cpu.max", b"max 100000\n"), ("cpu.max", b"100001 100000\n"),
    ("cpu.max.burst", b"1\n"), ("cpuset.cpus.effective", b"0-3\n"),
    ("cpuset.cpus.effective", b"\n")])
def test_wrong_or_unbounded_actual_limits_cannot_pass(fleet_resources, name, raw):
    with resources.FleetResourceGuard(fleet_resources) as guard:
        (groups._ROOT / "compute.slice/a.slice" / name).write_bytes(raw)
        with pytest.raises(FleetUnavailable): guard.require()


@pytest.mark.parametrize("target", ["control", "compute", "a", "b"])
def test_every_scope_is_checked_not_only_runner_service(fleet_resources, target):
    budget = next(b for b in (fleet_resources.control, fleet_resources.aggregate, *fleet_resources.roles) if b.name == target)
    with resources.FleetResourceGuard(fleet_resources) as guard:
        (groups._ROOT / budget.cgroup.lstrip("/") / "memory.max").write_bytes(b"max\n")
        with pytest.raises(FleetUnavailable): guard.require()


@pytest.mark.parametrize("fault", ["memory_sum", "quota_sum", "pids_sum", "headroom", "control_overlap",
                                  "split_siblings", "role_cpu_escape", "role_path", "duplicate", "swap", "boolean"])
def test_invalid_resource_plan_refuses_before_open(fleet_resources, monkeypatch, fault):
    p = fleet_resources
    if fault == "memory_sum": p = replace(p, aggregate=replace(p.aggregate, memory_bytes=7999))
    elif fault == "quota_sum": p = replace(p, aggregate=replace(p.aggregate, quota_us=199999))
    elif fault == "pids_sum": p = replace(p, aggregate=replace(p.aggregate, pids=799))
    elif fault == "headroom": p = replace(p, reserve_bytes=1001)
    elif fault == "control_overlap": p = replace(p, control=replace(p.control, cpus=(0, 1)))
    elif fault == "split_siblings": p = replace(p, siblings=((0, 1), (2, 3)))
    elif fault == "role_cpu_escape": p = replace(p, roles=(replace(p.roles[0], cpus=(1, 3)), p.roles[1]))
    elif fault == "role_path": p = replace(p, roles=(replace(p.roles[0], cgroup="/other.slice/a.slice"), p.roles[1]))
    elif fault == "duplicate": p = replace(p, roles=(p.roles[0], p.roles[0]))
    elif fault == "swap": p = replace(p, aggregate=replace(p.aggregate, swap_bytes=1))
    elif fault == "boolean": p = replace(p, control=replace(p.control, memory_bytes=True))
    monkeypatch.setattr(groups, "_open_anchor", lambda: pytest.fail("opened invalid policy"))
    with pytest.raises(FleetUnavailable): resources.FleetResourceGuard(p)


@pytest.mark.parametrize("fault", ["missing", "replace", "symlink", "fifo", "mode"])
def test_resource_descriptor_identity_is_retained(fleet_resources, fault):
    path = groups._ROOT / "compute.slice/a.slice/memory.max"
    with resources.FleetResourceGuard(fleet_resources) as guard:
        if fault == "mode": path.chmod(0o666)
        else:
            path.unlink()
            if fault == "replace": path.write_bytes(b"4000\n")
            elif fault == "symlink": path.symlink_to(path.parent / "pids.max")
            elif fault == "fifo": os.mkfifo(path)
        with pytest.raises(FleetUnavailable): guard.require()


@pytest.mark.parametrize("fault", ["limits", "topology", "context"])
def test_late_changes_do_not_return_partial_resource_success(fleet_resources, monkeypatch, fault):
    with resources.FleetResourceGuard(fleet_resources) as guard:
        original = groups._read
        reads = 0
        def read(fd, limit=4096):
            nonlocal reads
            result = original(fd, limit)
            if os.readlink(f"/proc/self/fd/{fd}").endswith("/compute.slice/b.slice/memory.max"):
                reads += 1
                if reads == 1:
                    if fault == "limits": (groups._ROOT / "control.slice/memory.max").write_bytes(b"999\n")
                    elif fault == "topology": monkeypatch.setattr(resources, "host_resources", lambda: resources.HostResources((0, 1), ((0,), (1,)), 10000))
                    else: monkeypatch.setattr(groups, "_context", lambda: (CONTEXT[0], (9, 9), CONTEXT[2]))
            return result
        monkeypatch.setattr(groups, "_read", read)
        with pytest.raises(FleetUnavailable): guard.require()


def test_close_and_constructor_failure_close_only_owned_fds(fleet_resources):
    def descriptors(): return set(os.listdir("/proc/self/fd"))
    before = descriptors()
    guard = resources.FleetResourceGuard(fleet_resources)
    assert len(descriptors()) > len(before)
    guard.close()
    guard.close()
    assert descriptors() == before
    with pytest.raises(FleetUnavailable): guard.require()
    (groups._ROOT / "compute.slice/b.slice/pids.max").unlink()
    with pytest.raises(FleetUnavailable): resources.FleetResourceGuard(fleet_resources)
    assert descriptors() == before


@pytest.mark.parametrize("raw", [b"", b"\n", b"0", b"0\n\n", b" 0\n", b"0 \n", b"+0\n", b"00\n",
    b"0,0\n", b"1,0\n", b"0-2,2\n", b"2-0\n", b"0,,1\n", b"-1\n", b"4096\n",
    b"0-9999\n", b"0\xff\n", b"0 " * 20000 + b"\n"])
def test_bad_or_unbounded_cpu_lists_are_rejected(raw):
    with pytest.raises(FleetUnavailable): resources._cpulist(raw)


@pytest.mark.parametrize("raw,expected", [(b"0\n", (0,)), (b"0-2,4,7-8\n", (0, 1, 2, 4, 7, 8)),
                                       (b"4095\n", (4095,))])
def test_kernel_cpu_ranges_preserve_exact_membership(raw, expected):
    assert resources._cpulist(raw) == expected


@pytest.mark.parametrize("field,value", [("quota_us", 0), ("quota_us", True), ("quota_us", 200001),
    ("period_us", 999), ("period_us", 1000001), ("memory_bytes", 0), ("swap_bytes", -1),
    ("pids", 0), ("pids", 1.0), ("cpus", (True,)), ("cpus", (2, 0)), ("cpus", (0, 0)),
    ("name", "../role"), ("cgroup", "/"), ("cgroup", "/compute.slice/../a.slice")])
def test_malformed_budget_is_not_a_resource_policy(fleet_resources, monkeypatch, field, value):
    policy = replace(fleet_resources, roles=(replace(fleet_resources.roles[0], **{field: value}), fleet_resources.roles[1]))
    monkeypatch.setattr(groups, "_open_anchor", lambda: pytest.fail("opened malformed policy"))
    with pytest.raises(FleetUnavailable): resources.FleetResourceGuard(policy)


@pytest.mark.parametrize("fault", ["memory", "online", "nonreciprocal", "missing", "zero_memory", "duplicate_memory"])
def test_native_host_reader_requires_complete_supported_kernel_evidence(monkeypatch, fault):
    rows = {resources._CPU_ROOT + "/online": b"0-3\n", "/proc/meminfo": b"MemTotal: 1000 kB\n"}
    for cpu in range(4):
        rows[f"{resources._CPU_ROOT}/cpu{cpu}/topology/core_cpus_list"] = b"0,2\n" if cpu % 2 == 0 else b"1,3\n"
    def read(path, limit):
        if path not in rows: raise FileNotFoundError(path)
        return rows[path]
    monkeypatch.setattr(groups, "_read_path", read)
    assert resources.host_resources() == resources.HostResources((0, 1, 2, 3), ((0, 2), (1, 3)), 1024000)
    if fault == "memory": rows["/proc/meminfo"] = b"MemTotal: 1000 MB\n"
    elif fault == "online": rows[resources._CPU_ROOT + "/online"] = b"0,1\n"
    elif fault == "nonreciprocal": rows[resources._CPU_ROOT + "/cpu2/topology/core_cpus_list"] = b"2\n"
    elif fault == "missing": del rows[resources._CPU_ROOT + "/cpu2/topology/core_cpus_list"]
    elif fault == "zero_memory": rows["/proc/meminfo"] = b"MemTotal: 0 kB\n"
    else: rows["/proc/meminfo"] *= 2
    with pytest.raises(FleetUnavailable): resources.host_resources()


def test_resource_guard_never_requires_idle_or_claims_process_cleanup(fleet_resources):
    for budget in (fleet_resources.control, fleet_resources.aggregate, *fleet_resources.roles):
        (groups._ROOT / budget.cgroup.lstrip("/") / "cgroup.events").write_bytes(b"populated 1\nfrozen 0\n")
    with resources.FleetResourceGuard(fleet_resources) as guard:
        guard.require()  # Resource configuration is distinct from population.
        assert guard.observe().authority == "resource_observation_not_readiness"
        (groups._ROOT / "compute.slice/cgroup.events").write_bytes(b"populated 1\nfrozen 1\n")
        with pytest.raises(FleetUnavailable, match="frozen"): guard.require()


@pytest.mark.parametrize("fault", ["missing", "duplicate", "unknown", "other_role", "root", "prefix",
                                  "noncanonical", "boolean_uid", "mutable", "untyped"])
def test_role_binding_rejects_omitted_or_escaped_service_budgets(fleet_resources, fault):
    roles: Any = configured_roles(fleet_resources)  # Deliberately malformed runtime inputs below.
    with resources.FleetResourceGuard(fleet_resources) as guard:
        guard.require_roles(roles)
        if fault == "missing": roles = roles[:1]
        elif fault == "duplicate": roles = (roles[0], roles[0])
        elif fault == "unknown": roles = (replace(roles[0], name="unknown"), roles[1])
        elif fault == "other_role": roles = (replace(roles[0], cgroup=roles[1].cgroup), roles[1])
        elif fault == "root": roles = (replace(roles[0], cgroup=fleet_resources.roles[0].cgroup), roles[1])
        elif fault == "prefix": roles = (replace(roles[0], cgroup="/compute.slice/a.slice-other/runner-a.service"), roles[1])
        elif fault == "noncanonical": roles = (replace(roles[0], cgroup="/compute.slice/a.slice/../runner-a.service"), roles[1])
        elif fault == "boolean_uid": roles = (replace(roles[0], uid=True), roles[1])
        elif fault == "mutable": roles = list(roles)
        else: roles = (object(), roles[1])
        with pytest.raises(FleetUnavailable): guard.require_roles(roles)
