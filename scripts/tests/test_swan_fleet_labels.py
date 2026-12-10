"""Operator label state over real leases; GitHub writes are explicit test seams."""

from copy import deepcopy
from dataclasses import replace
import fcntl
import os

import pytest

import swan_fleet_labels as labels
from swan_fleet_coordinator import FleetCoordinator, Peer
from swan_fleet_gate import FleetBusy, FleetGate, FleetUnavailable
from swan_fleet_work import WorkReadiness
from test_swan_fleet_coordinator import (InjectedDefaultDaemonGuard,
    InjectedHostActivityGuard, InjectedListenerRegistry)
from test_swan_fleet_work import controller, fleet_resources, scope  # noqa: F401

pytestmark = pytest.mark.skipif(labels.sys.platform != "linux", reason="Linux fleet gate")

@pytest.mark.parametrize("reported,canonical", [
    ("Linux", "linux"), ("macOS", "osx"), ("Windows", "windows"),
    ("linux", "linux"), ("osx", "osx"), ("macos", "osx"), ("windows", "windows"),
])
def test_runner_inventory_normalizes_known_provider_os_values(reported, canonical):
    row = InjectedGitHub(policy()).rows[31]
    row["os"] = reported
    before = deepcopy(row)
    assert labels.parse_runner(row).os == canonical
    assert row == before


@pytest.mark.parametrize("reported", ["LINUX", "Linux ", "darwin", "win", None, [], True])
def test_runner_inventory_rejects_unknown_os_values(reported):
    row = InjectedGitHub(policy()).rows[31]
    row["os"] = reported
    with pytest.raises(FleetUnavailable):
        labels.parse_runner(row)


def test_withdrawn_inventory_accepts_linux_with_unrelated_macos_runner(label_fleet):
    transactions, _, remote, _, _ = label_fleet
    for row in remote.rows.values():
        row["os"] = "Linux"
    remote.rows[31]["labels"] = label_rows(policy().runners[1].base_labels)
    remote.rows[99] = {
        "id": 99, "name": "mini", "os": "macOS", "status": "online", "busy": False,
        "labels": label_rows({"self-hosted", "macOS", "X64"}),
    }
    before = deepcopy(remote.rows)
    transactions.require_withdrawn()
    assert remote.rows == before
    assert remote.calls and all(method == "GET" for method, _ in remote.calls)



def test_provider_zero_label_ids_keep_exact_named_identity():
    rows = label_rows({"self-hosted", "Linux", "X64", "c-models-staged", "maple", "maple-family"})
    for row in rows:
        row["id"] = 0
    before = deepcopy(rows)
    assert labels.parse_labels(rows) == frozenset(row["name"] for row in rows)
    assert rows == before


@pytest.mark.parametrize("fault", ["negative", "boolean", "float", "huge", "duplicate_name", "alias", "duplicate_positive", "on_type"])
def test_zero_label_id_support_preserves_identity_denials(fault):
    rows = [{"id": 0, "name": "self-hosted", "type": "read-only"},
            {"id": 0, "name": "on", "type": "custom"}]
    if fault in {"negative", "boolean", "float", "huge"}:
        rows[0]["id"] = {"negative": -1, "boolean": False, "float": 0.0, "huge": 2**63}[fault]
    elif fault == "duplicate_name": rows[1]["name"] = "self-hosted"
    elif fault == "alias": rows[1]["name"] = "SELF-HOSTED"
    elif fault == "duplicate_positive": rows[0]["id"] = rows[1]["id"] = 17
    else: rows[1]["type"] = "read-only"
    with pytest.raises(FleetUnavailable):
        labels.parse_labels(rows)


def test_withdrawn_inventory_accepts_provider_zero_label_ids(label_fleet):
    transactions, _, remote, _, _ = label_fleet
    remote.rows[31]["labels"] = label_rows(policy().runners[1].base_labels)
    for row in remote.rows.values():
        for label in row["labels"]:
            label["id"] = 0
    before = deepcopy(remote.rows)
    transactions.require_withdrawn()
    assert remote.rows == before
    assert remote.calls and all(method == "GET" for method, _ in remote.calls)


def policy(*, two_compute=False):
    base = ("self-hosted", "Linux", "X64", "c-models-ci", "trusted-push")
    return labels.LabelPolicy("swan", (
        labels.RunnerBinding(30, "swan-control", "control", "control", base),
        labels.RunnerBinding(31, "swan-a", "a", "compute", (*base, "swan")),
        labels.RunnerBinding(32, "swan-b", "b", "compute" if two_compute else "staged",
            (*base, "swan") if two_compute else
            ("self-hosted", "Linux", "X64", "swan", "c-models-staged")),
    ))


def label_rows(names):
    return [{"id": index + 1, "name": name,
             "type": "read-only" if name in {"self-hosted", "Linux", "X64"} else "custom"}
            for index, name in enumerate(sorted(names))]


class InjectedGitHub:
    """Explicit API seam; never invokes gh or mutates real runner labels."""

    def __init__(self, reviewed):
        self.rows = {binding.runner_id: {
            "id": binding.runner_id, "name": binding.name, "os": "linux",
            "status": "offline" if binding.kind == "staged" else "online", "busy": False,
            "labels": label_rows(set(binding.base_labels) | ({"on"} if binding.kind != "staged" else set())),
        } for binding in reviewed.runners}
        self.calls = []

    def request(self, method, endpoint, budget):
        budget.check()
        self.calls.append((method, endpoint))
        suffix = endpoint.removeprefix(labels.PREFIX)
        if suffix.startswith("?"):
            page = int(suffix.rsplit("=", 1)[-1])
            rows = list(self.rows.values())
            return deepcopy({"total_count": len(rows), "runners": rows[(page - 1) * 100:page * 100]})
        row = self.rows[int(suffix.split("/")[1])]
        if method == "GET":
            return deepcopy(row)
        names = {label["name"] for label in row["labels"]}
        if method == "DELETE":
            names.remove("on")
        elif method == "POST":
            names.add("on")
        else:
            raise AssertionError("unexpected fixture method")
        row["labels"] = label_rows(names)
        return deepcopy({"total_count": len(names), "labels": row["labels"]})

    def enabled(self, runner_id):
        return any(item["name"] == "on" for item in self.rows[runner_id]["labels"])


@pytest.fixture
def label_fleet(controller, tmp_path, monkeypatch, request):
    subject, manager = controller
    root = tmp_path / "label-gate"
    FleetGate.initialize(root, owner_uid=os.getuid())
    api = labels.GhLabelAPI("/operator-label-fixture", "a" * 64)
    reviewed = policy(two_compute=getattr(request, "param", "") == "two_compute")
    remote = InjectedGitHub(reviewed)
    monkeypatch.setattr(api, "request", remote.request)
    with FleetGate(root, owner_uid=os.getuid()) as gate:
        transactions = labels.LabelController(reviewed, gate, api)
        readiness = WorkReadiness(subject, transactions)
        coordinator = FleetCoordinator(gate, subject.roles, readiness, owner_uid=os.getuid(),
            listener_registry=InjectedListenerRegistry(), resource_guard=subject.resources,
            host_activity_guard=InjectedHostActivityGuard(), default_daemon_guard=InjectedDefaultDaemonGuard())
        try:
            yield transactions, coordinator, remote, subject, manager
        finally:
            coordinator.close()


def test_withdraw_persists_drain_and_preserves_control_and_staging(label_fleet):
    transactions, coordinator, remote, _, _ = label_fleet
    transactions.withdraw()
    assert coordinator.gate.status() == {"drained": True, "leased": False}
    assert remote.enabled(30) and not remote.enabled(31) and not remote.enabled(32)
    assert [(verb, path) for verb, path in remote.calls if verb != "GET"] == [
        ("DELETE", labels.PREFIX + "/31/labels/on")]


def test_protocol_resume_cannot_bypass_label_restoration(label_fleet):
    transactions, coordinator, remote, _, _ = label_fleet
    remote.rows[31]["labels"] = label_rows(set(policy().runners[1].base_labels))
    operator = Peer(os.getpid(), os.getuid(), os.getgid(), -1)
    assert coordinator.dispatch(operator, {"action": "resume"}) == {"accepted": True}
    assert remote.enabled(31)
    assert not coordinator.gate.status()["drained"]
    assert ("POST", labels.PREFIX + "/31/labels") in remote.calls


def test_protocol_drain_withdraws_compute_labels(label_fleet):
    _, coordinator, remote, _, _ = label_fleet
    operator = Peer(os.getpid(), os.getuid(), os.getgid(), -1)
    assert coordinator.dispatch(operator, {"action": "drain"}) == {"accepted": True}
    assert not remote.enabled(31)


@pytest.mark.parametrize("key,value", [("name", []), ("kind", {}), ("role", []),
    ("base_labels", (*policy().runners[1].base_labels, "bad\nlabel")),
    ("base_labels", (*policy().runners[1].base_labels, "\ud800"))])
def test_malformed_policy_fields_fail_with_typed_denial(key, value):
    reviewed = policy()
    broken = replace(reviewed.runners[1], **{key: value})
    with pytest.raises(FleetUnavailable):
        labels.validate_policy(replace(reviewed, runners=(reviewed.runners[0], broken, reviewed.runners[2])))


@pytest.mark.parametrize("key,value", [("type", []), ("name", "\ud800")])
def test_malformed_label_fields_fail_with_typed_denial(key, value):
    row = {"id": 1, "name": "on", "type": "custom", key: value}
    with pytest.raises(FleetUnavailable): labels.parse_labels([row])


@pytest.mark.parametrize("key,value", [("status", []), ("os", {}), ("name", [])])
def test_malformed_runner_fields_fail_with_typed_denial(key, value):
    row = InjectedGitHub(policy()).rows[31]
    row[key] = value
    with pytest.raises(FleetUnavailable): labels.parse_runner(row)


@pytest.mark.parametrize("state", ["offline", "busy"])
def test_restore_refuses_changed_target_before_post(label_fleet, state):
    transactions, _, remote, _, _ = label_fleet
    transactions.withdraw()
    if state == "offline": remote.rows[31]["status"] = "offline"
    else: remote.rows[31]["busy"] = True
    with pytest.raises((FleetBusy, FleetUnavailable)):
        transactions._mutate(transactions.policy.runners[1], enabled=True, budget=labels.account._Budget())
    assert not any(method == "POST" for method, _ in remote.calls)


@pytest.mark.parametrize("fault", ["missing", "extra_host", "renamed", "changed_id", "changed_os",
    "base_label", "staged_on", "control_off", "duplicate_name", "duplicate_id"])
def test_incomplete_or_changed_host_inventory_denies_before_write(label_fleet, fault):
    transactions, coordinator, remote, _, _ = label_fleet
    if fault == "missing": del remote.rows[32]
    elif fault == "extra_host":
        remote.rows[99] = {**deepcopy(remote.rows[31]), "id": 99, "name": "swan-extra"}
    elif fault == "renamed": remote.rows[31]["name"] = "maple-a"
    elif fault == "changed_id": remote.rows[31]["id"] = 99
    elif fault == "changed_os": remote.rows[31]["os"] = "osx"
    elif fault == "base_label": remote.rows[31]["labels"] = label_rows({"Linux", "on"})
    elif fault == "staged_on": remote.rows[32]["labels"] = label_rows({*policy().runners[2].base_labels, "on"})
    elif fault == "control_off": remote.rows[30]["labels"] = label_rows(policy().runners[0].base_labels)
    elif fault == "duplicate_name": remote.rows[32]["name"] = "SWAN-A"
    else: remote.rows[32]["id"] = 31
    with pytest.raises(FleetUnavailable): transactions.withdraw()
    assert coordinator.gate.status()["drained"]
    assert not any(method != "GET" for method, _ in remote.calls)


def test_other_host_labels_are_not_part_of_this_host_transaction(label_fleet):
    transactions, coordinator, remote, _, _ = label_fleet
    remote.rows[99] = {**deepcopy(remote.rows[31]), "id": 99, "name": "maple-a",
        "labels": label_rows({"self-hosted", "Linux", "X64", "maple", "on"})}
    before = deepcopy(remote.rows[99])
    transactions.withdraw()
    transactions.restore(coordinator)
    assert remote.rows[99] == before
    assert not any("/99" in endpoint for _, endpoint in remote.calls)


@pytest.mark.parametrize("fault", ["short", "changed_total", "duplicate", "missing_field"])
def test_partial_paginated_inventory_is_not_complete_host_evidence(label_fleet, monkeypatch, fault):
    transactions, coordinator, remote, _, _ = label_fleet
    for number in range(100, 201):
        remote.rows[number] = {**deepcopy(remote.rows[31]), "id": number, "name": f"other-{number}",
            "labels": label_rows({"self-hosted", "Linux", "X64", "on"})}
    original = remote.request
    def request(method, endpoint, budget):
        value = original(method, endpoint, budget)
        if endpoint.endswith("page=2"):
            if fault == "short": value["runners"].pop()
            elif fault == "changed_total": value["total_count"] += 1
            elif fault == "duplicate": value["runners"][0] = deepcopy(remote.rows[30])
            else: del value["total_count"]
        return value
    monkeypatch.setattr(transactions.api, "request", request)
    with pytest.raises(FleetUnavailable): transactions.withdraw()
    assert coordinator.gate.status()["drained"]
    assert not any(method != "GET" for method, _ in remote.calls)


def test_complete_pagination_keeps_other_host_rows_and_changes_only_compute(label_fleet):
    transactions, _, remote, _, _ = label_fleet
    for number in range(100, 201):
        remote.rows[number] = {**deepcopy(remote.rows[31]), "id": number, "name": f"other-{number}",
            "labels": label_rows({"self-hosted", "Linux", "X64", "on"})}
    transactions.withdraw()
    assert any(endpoint.endswith("page=2") for _, endpoint in remote.calls)
    assert all(remote.enabled(number) for number in range(100, 201))
    assert not remote.enabled(31)


def test_live_ci_lease_survives_withdrawal_and_prevents_restore(label_fleet):
    transactions, coordinator, remote, _, manager = label_fleet
    coordinator.gate.resume(lambda: None)  # Explicit readiness seam to create an owned test CI lease.
    with coordinator.gate.admit_ci(lambda: None) as lease:
        with pytest.raises(FleetBusy): transactions.withdraw()
        assert not remote.enabled(31)
        assert coordinator.gate.status() == {"drained": True, "leased": True}
        with pytest.raises(FleetBusy): transactions.restore(coordinator)
        assert os.fstat(lease._descriptor).st_ino and not manager.stops()
        assert coordinator.fatal is None


def test_live_work_and_terminal_cleanup_hold_ex_through_label_restore(label_fleet):
    transactions, coordinator, remote, subject, manager = label_fleet
    transactions.withdraw()
    operator = Peer(os.getpid(), os.getuid(), os.getgid(), -1)
    coordinator.dispatch(operator, {"action": "work", "argv": ["/usr/bin/true"]})
    original = subject.active
    with pytest.raises(FleetBusy): transactions.restore(coordinator)
    assert subject.active is original and coordinator.work is not None
    assert coordinator.gate.status()["leased"] and not remote.enabled(31)
    assert not manager.stops()
    manager.terminal()
    coordinator.poll()
    assert coordinator.work is None and subject.active is None
    transactions.restore(coordinator)
    assert remote.enabled(31) and not coordinator.gate.status()["drained"]


def test_restore_holds_transition_and_ex_during_every_post(label_fleet, monkeypatch):
    transactions, coordinator, remote, _, _ = label_fleet
    transactions.withdraw()
    original = remote.request
    def request(method, endpoint, budget):
        if method == "POST":
            assert coordinator.gate._drained()
            assert getattr(coordinator._mutex, "_is_owned")()
            for filename in ("work.lock", "transition.lock"):
                with (coordinator.gate.root / filename).open("rb") as descriptor:
                    with pytest.raises(BlockingIOError):
                        fcntl.flock(descriptor, fcntl.LOCK_SH | fcntl.LOCK_NB)
        return original(method, endpoint, budget)
    monkeypatch.setattr(transactions.api, "request", request)
    transactions.restore(coordinator)
    assert remote.enabled(31) and not coordinator.gate.status()["drained"]


@pytest.mark.parametrize("label_fleet", ["two_compute"], indirect=True)
@pytest.mark.parametrize("failure", ["before", "after", "rollback"])
def test_partial_restore_is_fatal_drained_and_never_claims_failed_rollback(label_fleet, monkeypatch, failure):
    transactions, coordinator, remote, _, manager = label_fleet
    transactions.withdraw()
    original = remote.request
    def request(method, endpoint, budget):
        if method == "POST" and endpoint.endswith("/32/labels"):
            if failure == "after": original(method, endpoint, budget)
            raise FleetUnavailable("injected lost API response")
        if failure == "rollback" and method == "DELETE":
            raise FleetUnavailable("injected rollback failure")
        return original(method, endpoint, budget)
    monkeypatch.setattr(transactions.api, "request", request)
    with pytest.raises(FleetUnavailable): transactions.restore(coordinator)
    assert coordinator.fatal and coordinator.gate.status()["drained"]
    assert remote.enabled(31) is (failure == "rollback")
    assert not remote.enabled(32) and remote.enabled(30)
    assert not manager.stops()


def test_last_readiness_failure_rewithdraws_restored_labels(label_fleet, monkeypatch):
    transactions, coordinator, remote, _, _ = label_fleet
    transactions.withdraw()
    original = coordinator._idle_ready
    def ready(callback, *args, **kwargs):
        original(callback, *args, **kwargs)
        if remote.enabled(31): raise FleetBusy("injected late residue")
    monkeypatch.setattr(coordinator, "_idle_ready", ready)
    with pytest.raises(FleetUnavailable): transactions.restore(coordinator)
    assert coordinator.fatal and coordinator.gate.status()["drained"]
    assert not remote.enabled(31)


@pytest.mark.parametrize("fault", ["labels", "roles", "role_identity", "resources"])
def test_restore_requires_same_complete_work_coordinator_binding(label_fleet, fault):
    transactions, coordinator, remote, _, _ = label_fleet
    if fault == "labels": coordinator.readiness.labels = object()
    elif fault == "roles": coordinator.roles_by_name.pop("b")
    elif fault == "role_identity": coordinator.roles_by_name["a"] = replace(coordinator.roles_by_name["a"])
    else: coordinator.resource_guard = object()
    with pytest.raises(FleetUnavailable): transactions.restore(coordinator)
    assert not remote.calls and coordinator.gate.status()["drained"]


@pytest.mark.parametrize("field", ["gate", "policy", "api"])
def test_original_label_controller_objects_cannot_be_swapped(label_fleet, field):
    transactions, coordinator, remote, _, _ = label_fleet
    setattr(transactions, field, object())
    with pytest.raises(FleetUnavailable): transactions.withdraw()
    assert not remote.calls and coordinator.gate.status()["drained"]


def test_readiness_subclass_is_not_the_reviewed_concrete_adapter(label_fleet):
    transactions, coordinator, remote, subject, _ = label_fleet
    class AlternateReadiness(WorkReadiness):
        pass
    coordinator.readiness = AlternateReadiness(subject, transactions)
    with pytest.raises(FleetUnavailable): transactions.restore(coordinator)
    assert not remote.calls and coordinator.gate.status()["drained"]


@pytest.mark.parametrize("fault", ["adapter", "role_object", "uid_map"])
def test_late_coordinator_binding_drift_never_opens_admission(label_fleet, monkeypatch, fault):
    transactions, coordinator, remote, subject, _ = label_fleet
    transactions.withdraw()
    original = remote.request
    def request(method, endpoint, budget):
        result = original(method, endpoint, budget)
        if method == "POST":
            if fault == "adapter": coordinator.readiness = WorkReadiness(subject, transactions)
            elif fault == "role_object": coordinator.roles_by_name["a"] = replace(coordinator.roles_by_name["a"])
            else: coordinator.roles[9999] = coordinator.roles.pop(subject.roles[0].uid)
        return result
    monkeypatch.setattr(transactions.api, "request", request)
    with pytest.raises(FleetUnavailable): transactions.restore(coordinator)
    assert coordinator.fatal and coordinator.gate.status()["drained"]
    assert not remote.enabled(31)


@pytest.mark.parametrize("fault", ["root_mode", "lock_mode", "lock_replaced", "seal", "closed"])
def test_changed_real_gate_denies_before_any_api_call(label_fleet, fault):
    transactions, coordinator, remote, _, _ = label_fleet
    root = coordinator.gate.root
    if fault == "root_mode": root.chmod(0o755)
    elif fault == "lock_mode": (root / "work.lock").chmod(0o644)
    elif fault == "lock_replaced":
        (root / "work.lock").rename(root / "preserved-work.lock")
        (root / "work.lock").touch(mode=0o600)
    elif fault == "seal": (root / "identity.json").write_bytes(b"{}\n")
    else: coordinator.gate.close()
    with pytest.raises(FleetUnavailable): transactions.withdraw()
    assert not remote.calls
    if fault in {"root_mode", "seal", "closed"}:
        with pytest.raises(FleetUnavailable): coordinator.close()


def test_explicit_policy_rejects_control_as_enabled_compute():
    with pytest.raises(FleetUnavailable):
        labels.validate_policy(labels.LabelPolicy("swan", (
            labels.RunnerBinding(30, "swan-control", "control", "compute", ("Linux", "X64", "self-hosted")),)))


def test_label_parser_rejects_case_colliding_on_labels():
    with pytest.raises(FleetUnavailable):
        labels.parse_labels([{"id":1,"name":"on","type":"custom"},
                             {"id":2,"name":"ON","type":"custom"}])
