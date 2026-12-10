#!/usr/bin/env python3
"""Operator label transactions composed with the real fleet gate, not deployment."""

from __future__ import annotations

from dataclasses import dataclass
import os
import re
import sys

import swan_fleet_account_census as account
from swan_fleet_coordinator import FleetCoordinator
from swan_fleet_gate import FleetBusy, FleetGate, FleetUnavailable
from swan_fleet_label_api import GhLabelAPI, PREFIX
from swan_fleet_work import WorkReadiness


@dataclass(frozen=True)
class RunnerBinding:
    runner_id: int
    name: str
    role: str
    kind: str  # compute, staged, control
    base_labels: tuple[str, ...]  # Exact labels except on; not discovered eligibility.


@dataclass(frozen=True)
class LabelPolicy:
    host: str
    runners: tuple[RunnerBinding, ...]


@dataclass(frozen=True)
class RunnerView:
    runner_id: int
    name: str
    status: str
    busy: bool
    os: str
    labels: frozenset[str]


def _number(value: object) -> bool:
    return type(value) is int and 0 < value < 2**63


def _label_name(value: object) -> bool:
    return type(value) is str and 1 <= len(value) <= 256 and value.isprintable()


def parse_labels(value: object) -> frozenset[str]:
    """Require unique names/positive IDs; provider zero IDs carry no identity."""
    if type(value) is not list or not 1 <= len(value) <= 100:
        raise FleetUnavailable("complete bounded runner labels required")
    names, ids = set(), set()
    folded = set()
    for label in value:
        if (type(label) is not dict or set(label) != {"id", "name", "type"}
                or type(label["id"]) is not int or not 0 <= label["id"] < 2**63
                or (label["id"] != 0 and label["id"] in ids)
                or not _label_name(label["name"])
                or label["name"].casefold() in folded or type(label["type"]) is not str
                or label["type"] not in {"custom", "read-only"}
                or (label["name"].casefold() == "on" and (label["name"] != "on" or label["type"] != "custom"))):
            raise FleetUnavailable("runner label identity is malformed or ambiguous")
        names.add(label["name"])
        folded.add(label["name"].casefold())
        ids.add(label["id"])
    return frozenset(names)


def parse_runner(value: object) -> RunnerView:
    """Read the exact fields needed for identity and eligibility decisions."""
    # Provider display names and documented lowercase values share canonical identities.
    operating_systems = {"Linux": "linux", "linux": "linux", "macOS": "osx",
        "macos": "osx", "osx": "osx", "Windows": "windows", "windows": "windows"}
    required = {"id", "name", "status", "busy", "os", "labels"}
    if (type(value) is not dict or not required <= value.keys() or not _number(value["id"])
            or type(value["name"]) is not str or re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", value["name"]) is None
            or type(value["status"]) is not str or value["status"] not in {"online", "offline"}
            or type(value["busy"]) is not bool
            or type(value["os"]) is not str or value["os"] not in operating_systems):
        raise FleetUnavailable("runner inventory identity unavailable")
    return RunnerView(value["id"], value["name"], value["status"], value["busy"], operating_systems[value["os"]],
                      parse_labels(value["labels"]))


def validate_policy(policy: LabelPolicy) -> None:
    """Validate a reviewed host allocation without discovering eligibility."""
    if (type(policy) is not LabelPolicy or type(policy.host) is not str or policy.host not in {"swan", "maple"}
            or type(policy.runners) is not tuple or not 1 <= len(policy.runners) <= 8):
        raise FleetUnavailable("explicit host label policy required")
    ids, names, roles = set(), set(), set()
    for binding in policy.runners:
        if (type(binding) is not RunnerBinding or not _number(binding.runner_id)
                or type(binding.name) is not str or type(binding.role) is not str
                or type(binding.kind) is not str
                or binding.runner_id in ids or binding.name in names or binding.role in roles
                or type(binding.role) is not str or re.fullmatch(r"[a-z][a-z0-9-]{0,63}", binding.role) is None
                or binding.name != policy.host + "-" + binding.role
                or binding.kind not in {"compute", "staged", "control"}
                or (binding.role == "control") != (binding.kind == "control")
                or type(binding.base_labels) is not tuple or not 1 <= len(binding.base_labels) <= 99
                or any(not _label_name(label) for label in binding.base_labels)
                or len({label.casefold() for label in binding.base_labels}) != len(binding.base_labels)
                or any(label.casefold() == "on" for label in binding.base_labels)
                or not {"self-hosted", "Linux", "X64"} <= set(binding.base_labels)):
            raise FleetUnavailable("invalid or aliased reviewed runner binding")
        base = set(binding.base_labels)
        if (binding.kind == "staged" and ("c-models-staged" not in base or {"trusted-push", "c-models-ci"} & base)
                or binding.kind != "staged" and (not {"trusted-push", "c-models-ci"} <= base or "c-models-staged" in base)
                or binding.kind != "control" and policy.host not in base):
            raise FleetUnavailable("reviewed runner eligibility or staging policy is inconsistent")
        ids.add(binding.runner_id); names.add(binding.name); roles.add(binding.role)
    if policy.host == "swan" and "control" not in roles:
        raise FleetUnavailable("Swan control reservation must be explicit")


class LabelController:
    """Root/operator-owned labels; callers retain the actual gate and credentials."""

    def __init__(self, policy: LabelPolicy, gate: FleetGate, api: GhLabelAPI):
        validate_policy(policy)
        if type(gate) is not FleetGate or type(api) is not GhLabelAPI:
            raise FleetUnavailable("labels require concrete gate and operator API")
        self.policy, self.gate, self.api = policy, gate, api
        self._original = (policy, gate, api)

    def _check(self) -> None:
        if (sys.platform != "linux" or any(current is not original for current, original in
                       zip((self.policy, self.gate, self.api), self._original, strict=True))
                or os.geteuid() != self.gate.owner_uid):
            raise FleetUnavailable("original operator label context changed")
        try:
            self.gate._check_directory()
            for name in self.gate.LOCKS:
                descriptor = self.gate._open_checked(name)
                os.close(descriptor)
            self.gate._check_seal()
            self.gate._drained()
        except OSError as exc:
            raise FleetUnavailable("operator label gate identity unavailable") from exc

    def _request(self, method: str, endpoint: str, budget: account._Budget) -> dict:
        self._check()
        budget.check()
        value = self.api.request(method, endpoint, budget)
        self._check()
        budget.check()
        if type(value) is not dict:
            raise FleetUnavailable("operator API response is unavailable")
        return value

    def _inventory(self, budget: account._Budget) -> dict[int, RunnerView]:
        result, names, total = {}, set(), None
        for page in range(1, 9):
            value = self._request("GET", PREFIX + f"?per_page=100&page={page}", budget)
            if (set(value) != {"total_count", "runners"} or type(value["total_count"]) is not int
                    or not 1 <= value["total_count"] <= 800 or type(value["runners"]) is not list
                    or len(value["runners"]) != min(100, value["total_count"] - (page - 1) * 100)
                    or (total is not None and total != value["total_count"])):
                raise FleetUnavailable("incomplete or changing paginated runner inventory")
            total = value["total_count"]
            for raw in value["runners"]:
                runner = parse_runner(raw)
                if runner.runner_id in result or runner.name.casefold() in names:
                    raise FleetUnavailable("duplicate paginated runner identity")
                result[runner.runner_id] = runner
                names.add(runner.name.casefold())
            if len(result) == total:
                return result
        raise FleetUnavailable("runner inventory exceeds bounded pagination")

    def _host(self, inventory: dict[int, RunnerView]) -> dict[int, RunnerView]:
        p = self.policy
        expected = {binding.runner_id:binding for binding in p.runners}
        actual = {number:runner for number, runner in inventory.items()
            if runner.name.casefold().startswith(p.host + "-") or p.host in {v.casefold() for v in runner.labels}
            or number in expected}
        if set(actual) != set(expected):
            raise FleetUnavailable("host runner coverage differs from reviewed policy")
        for number, binding in expected.items():
            runner = actual[number]
            maple_promoted = (p.host, binding.runner_id, binding.name, binding.kind) == (
                "maple", 36, "maple-family", "staged")
            label_mismatch = runner.labels - {"on"} != frozenset(binding.base_labels)
            if maple_promoted:
                allowed_labels = frozenset(binding.base_labels) | frozenset({
                    "trusted-push", "c-models-ci", "c-models-linux-complete", "on"})
                label_mismatch = (
                    not runner.labels <= allowed_labels
                    or not frozenset(binding.base_labels) <= runner.labels)
            if (runner.name != binding.name or runner.os != "linux"
                    or label_mismatch
                    or (binding.kind == "staged" and "on" in runner.labels
                        and not maple_promoted)
                    or (binding.kind == "control" and "on" not in runner.labels)):
                raise FleetUnavailable("runner identity, labels or staging policy changed")
        return actual

    def _observe(self, budget: account._Budget, *, enabled: bool | None = None) -> dict[int, RunnerView]:
        result = self._host(self._inventory(budget))
        for binding in self.policy.runners:
            runner = result[binding.runner_id]
            if binding.kind == "compute" and enabled is not None:
                if ("on" in runner.labels) is not enabled:
                    raise FleetUnavailable("compute label state differs from requested transaction")
                if enabled and runner.status != "online":
                    raise FleetUnavailable("compute runner is not online for restore")
        return result

    def _mutate(self, binding: RunnerBinding, *, enabled: bool, budget: account._Budget) -> None:
        # Fresh ID/name/base policy check before every write, not a discovered ID.
        runner = parse_runner(self._request("GET", PREFIX + f"/{binding.runner_id}", budget))
        if (binding.kind != "compute" or runner.runner_id != binding.runner_id or runner.name != binding.name
                or runner.os != "linux" or runner.labels - {"on"} != frozenset(binding.base_labels)):
            raise FleetUnavailable("mutation target differs from reviewed compute role")
        if enabled and (runner.status != "online" or runner.busy):
            raise FleetBusy("compute target changed readiness before label restore")
        if ("on" in runner.labels) is enabled:
            return
        endpoint = PREFIX + f"/{binding.runner_id}/labels" + ("" if enabled else "/on")
        value = self._request("POST" if enabled else "DELETE", endpoint, budget)
        if (set(value) != {"total_count", "labels"} or type(value["total_count"]) is not int
                or type(value["labels"]) is not list or value["total_count"] != len(value["labels"])
                or parse_labels(value["labels"]) != frozenset(binding.base_labels) | ({"on"} if enabled else set())):
            raise FleetUnavailable("label mutation response differs from requested exact result")

    def require_withdrawn(self) -> None:
        """Fresh observation for WorkReadiness; caller already retains EX/transition."""
        self._check()
        if not self.gate._drained():
            raise FleetUnavailable("label withdrawal requires persistent drain")
        budget = account._Budget()
        for _ in range(2):
            view = self._observe(budget, enabled=False)
            if any(view[b.runner_id].busy for b in self.policy.runners if b.kind != "control"):
                raise FleetBusy("GitHub still reports compute activity")
        if not self.gate._drained():
            raise FleetUnavailable("drain disappeared during label observation")

    def withdraw(self) -> None:
        """Persist denial before removing eligibility; active jobs are never cancelled."""
        self._check()
        self.gate.begin_drain()
        with self.gate._transition():
            if not self.gate._drained():
                raise FleetUnavailable("drain changed before label withdrawal")
            budget = account._Budget()
            self._observe(budget)
            for binding in self.policy.runners:
                if binding.kind == "compute":
                    self._mutate(binding, enabled=False, budget=budget)
            self.require_withdrawn()
            self.gate._lease(exclusive=True).close()  # Busy remains denied after labels were removed.

    def restore(self, coordinator: FleetCoordinator) -> None:
        """Restore only inside this coordinator's complete idle readiness and real EX."""
        self._check()
        if type(coordinator) is not FleetCoordinator or coordinator.gate is not self.gate:
            raise FleetUnavailable("label restoration requires the original complete coordinator binding")
        readiness = coordinator.readiness
        if not isinstance(readiness, WorkReadiness) or type(readiness) is not WorkReadiness:
            raise FleetUnavailable("label restoration requires the concrete work adapter")
        if (readiness.labels is not self or
                set(coordinator.roles_by_name) != {b.role for b in self.policy.runners if b.kind != "control"}):
            raise FleetUnavailable("label restoration requires the original complete coordinator binding")
        work = readiness.work
        roles = work.roles
        resources = work.resources
        def bound() -> None:
            self._check()
            if (coordinator.gate is not self.gate or coordinator.readiness is not readiness
                    or readiness.labels is not self or readiness.work is not work
                    or coordinator.resource_guard is not resources or work.resources is not resources
                    or work.roles is not roles or len(coordinator.roles_by_name) != len(roles)
                    or len(coordinator.roles) != len(roles)
                    or any(coordinator.roles_by_name.get(role.name) is not role
                           or coordinator.roles.get(role.uid) is not role for role in roles)):
                raise FleetUnavailable("label restoration coordinator binding changed")
        with coordinator._mutex:
            if coordinator.fatal is not None or coordinator._closed:
                raise FleetUnavailable("coordinator requires reconciliation before label restore")
            bound()
            self.withdraw()
            def ready() -> None:
                bound()
                coordinator._idle_ready(readiness.before_resume)
                self.require_withdrawn()
                bound()
                budget = account._Budget()
                for binding in self.policy.runners:
                    if binding.kind == "compute":
                        self._mutate(binding, enabled=True, budget=budget)
                        bound()
                self._observe(budget, enabled=True)
                coordinator._idle_ready(readiness.before_resume)
                self._observe(budget, enabled=True)
                bound()
            try:
                self.gate.resume(ready)
            except BaseException as exc:
                failure = coordinator._fault(exc)  # Persistent denial precedes any rollback API attempt.
                try:
                    self.withdraw()
                except BaseException:
                    pass  # Unknown API state stays fatal/drained; never claim rollback succeeded.
                raise failure from exc
