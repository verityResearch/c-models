"""Commissioning observations only; root metadata and provider I/O are explicit seams."""
from copy import deepcopy
from dataclasses import replace
import os
from pathlib import Path
import socket
import sys

import pytest

import swan_fleet_commissioning as commissioning
import swan_fleet_install as install
import swan_fleet_labels as labels
from swan_fleet_gate import FleetGate, FleetBusy, FleetUnavailable
from test_swan_fleet_labels import InjectedGitHub, label_rows
from test_swan_fleet_install import candidate, native, git_source  # noqa: F401

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux commissioning guards")


@pytest.fixture
def stopped_labels(tmp_path, monkeypatch):
    policy = labels.LabelPolicy("maple", (labels.RunnerBinding(
        36, "maple-family", "family", "staged",
        ("self-hosted", "Linux", "X64", "c-models-staged", "maple", "maple-family")),))
    root = tmp_path / "gate"
    FleetGate.initialize(root, owner_uid=os.getuid())
    api = labels.GhLabelAPI("/operator-commissioning-fixture", "a" * 64)
    remote = InjectedGitHub(policy)
    remote.rows[36].update(status="offline", os="Linux")
    monkeypatch.setattr(api, "request", remote.request)
    with FleetGate(root, owner_uid=os.getuid()) as gate:
        gate.begin_drain()
        yield labels.LabelController(policy, gate, api), remote


def test_commissioning_observes_offline_staging_without_provider_writes(stopped_labels):
    controller, remote = stopped_labels
    remote.rows[99] = {
        "id": 99, "name": "mini", "os": "macOS", "status": "online", "busy": False,
        "labels": label_rows({"self-hosted", "macOS", "X64"}),
    }
    before = deepcopy(remote.rows)
    commissioning._require_staged_offline(controller)
    assert remote.rows == before
    assert len(remote.calls) == 2
    assert all(method == "GET" for method, _ in remote.calls)


def test_commissioning_allows_owner_promoted_trusted_labels(stopped_labels):
    controller, remote = stopped_labels
    remote.rows[36]["labels"] = label_rows({
        item["name"] for item in remote.rows[36]["labels"]
    } | {"trusted-push", "c-models-ci", "c-models-linux-complete", "on"})

    before = deepcopy(remote.rows)
    commissioning._require_staged_offline(controller)
    assert remote.rows == before
    assert len(remote.calls) == 2
    assert all(method == "GET" for method, _ in remote.calls)


@pytest.mark.parametrize("fault", ["online", "busy", "rogue", "id", "name", "os", "extra"])
@pytest.mark.parametrize("observation", [1, 2])
def test_commissioning_refuses_provider_drift_on_either_observation(stopped_labels, monkeypatch, fault, observation):
    controller, remote = stopped_labels
    request = remote.request
    calls = 0
    def changed(method, endpoint, budget):
        nonlocal calls
        calls += 1
        if calls == observation:
            row = remote.rows[36]
            if fault == "online": row["status"] = "online"
            elif fault == "busy": row["busy"] = True
            elif fault == "rogue":
                row["labels"] = label_rows({item["name"] for item in row["labels"]} |
                    {"unreviewed-prod"})
            elif fault == "id": row["id"] = 37
            elif fault == "name": row["name"] = "maple-other"
            elif fault == "os": row["os"] = "Windows"
            else:
                remote.rows[37] = {**deepcopy(row), "id": 37, "name": "maple-other"}
        return request(method, endpoint, budget)
    monkeypatch.setattr(controller.api, "request", changed)
    with pytest.raises((FleetUnavailable, FleetBusy)):
        commissioning._require_staged_offline(controller)
    assert all(method == "GET" for method, _ in remote.calls)


@pytest.mark.parametrize("fault", ["untyped", "other_id", "other_role", "extra_label", "undrained"])
def test_commissioning_scope_denies_before_provider_io(stopped_labels, fault):
    controller, remote = stopped_labels
    subject = controller
    if fault == "untyped":
        subject = object()
    elif fault == "undrained":
        controller.gate.resume(lambda: None)
    else:
        old = controller.policy.runners[0]
        change = {
            "other_id": {"runner_id": 37},
            "other_role": {"role": "other", "name": "maple-other"},
            "extra_label": {"base_labels": (*old.base_labels, "unreviewed")},
        }[fault]
        policy = replace(controller.policy, runners=(replace(old, **change),))
        subject = labels.LabelController(policy, controller.gate, controller.api)
    with pytest.raises(FleetUnavailable):
        commissioning._require_staged_offline(subject)
    assert remote.calls == []


@pytest.fixture
def protected_tree(tmp_path_factory, monkeypatch):
    root = tmp_path_factory.mktemp("commissioning")
    (root / "run/c-models-fleet").mkdir(parents=True)
    for path in (root, root / "run", root / "run/c-models-fleet"):
        path.chmod(0o755)
    monkeypatch.setattr(install, "_root_handle", lambda: (
        os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW), str(root)))
    monkeypatch.setattr(install, "_root_owned",
        lambda info: info.st_uid == os.getuid() and info.st_gid == os.getgid())
    tree = install._Tree(lambda: None)
    try:
        yield tree, root / "run/c-models-fleet/admission.sock"
    finally:
        tree.close()


def test_commissioning_absence_holds_parent_without_creating_socket(protected_tree):
    tree, path = protected_tree
    before = set(path.parent.iterdir())
    commissioning._require_admission_absent(tree)
    assert set(path.parent.iterdir()) == before
    assert "/run/c-models-fleet" in tree.nodes


@pytest.mark.parametrize("kind", ["file", "directory", "dangling_symlink", "socket"])
def test_commissioning_preserves_any_existing_admission_entry(protected_tree, kind):
    tree, path = protected_tree
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        if kind == "file": path.write_bytes(b"preserve this evidence")
        elif kind == "directory": path.mkdir()
        elif kind == "dangling_symlink": path.symlink_to("missing-target")
        else: listener.bind(str(path))
        before = path.lstat()
        with pytest.raises((ValueError, FleetUnavailable)):
            commissioning._require_admission_absent(tree)
        after = path.lstat()
        assert (before.st_dev, before.st_ino, before.st_mode) == (after.st_dev, after.st_ino, after.st_mode)


def test_commissioning_refuses_admission_parent_replacement(protected_tree):
    tree, path = protected_tree
    commissioning._require_admission_absent(tree)
    parent = path.parent
    parent.rename(parent.with_name("preserved"))
    parent.mkdir(mode=0o755)
    with pytest.raises((ValueError, FleetUnavailable)):
        commissioning._require_admission_absent(tree)
    assert not path.exists()


@pytest.mark.parametrize("after_exchange", [1, 2, 3])
@pytest.mark.parametrize("fault", ["provider_online", "admission_entry"])
def test_guarded_transaction_preserves_each_prefix_on_late_activity(
        candidate, native, stopped_labels, monkeypatch, after_exchange, fault):
    from test_swan_fleet_install import (
        assert_commissioned, commissioning_deliveries, deliver)
    deliver(candidate)
    pair = commissioning_deliveries(candidate)
    controller, remote = stopped_labels
    admission = native.root / "run/c-models-fleet/admission.sock"
    admission.parent.mkdir(parents=True)
    admission.parent.parent.chmod(0o755)
    admission.parent.chmod(0o755)
    exchanges = 0
    original = commissioning._exchange_nodes
    def exchange(tree, left, right):
        nonlocal exchanges
        original(tree, left, right)
        exchanges += 1
        if exchanges == after_exchange:
            if fault == "provider_online":
                remote.rows[36]["status"] = "online"
            else:
                admission.write_bytes(b"preserve unresolved admission entry")
    def transact(recover):
        # Actual gate locks and filesystem writes; privileged/provider observations
        # remain injected. This is not a protected native caller or host acceptance.
        with controller.gate._transition(), controller.gate._lease(exclusive=True):
            tree = install._Tree(lambda: None)
            def require():
                commissioning._require_staged_offline(controller)
                commissioning._require_admission_absent(tree)
            try:
                commissioning._transaction(tree, *pair, scope_sha256="f" * 64,
                    require=require, recover=recover)
            finally:
                tree.close()
    before_fds = len(os.listdir("/proc/self/fd"))
    with monkeypatch.context() as patch:
        patch.setattr(commissioning, "_exchange_nodes", exchange)
        with pytest.raises((FleetBusy, FleetUnavailable, ValueError)) as denial:
            transact(False)
    assert exchanges == after_exchange, str(denial.value)
    assert controller.gate.status() == {"drained": True, "leased": False}
    assert not (native.root / commissioning.SOURCE_STAGE.lstrip("/") / "complete.json").exists()
    for index, (name, target, staged, kind) in enumerate(commissioning._SLOTS):
        for path, version in ((target, int(index < after_exchange)), (staged, int(index >= after_exchange))):
            delivery = pair[version]
            actual = native.root / path.lstrip("/")
            if kind == "directory":
                assert {p.name: p.read_bytes() for p in actual.iterdir()} == dict(delivery.sources)
            else:
                assert actual.read_bytes() == (pair[2 + version] if name == "policy" else delivery.manifest)
    snapshot = {str(p.relative_to(native.root)): p.read_bytes()
        for p in native.root.rglob("*") if p.is_file()}
    with pytest.raises((FleetBusy, FleetUnavailable, ValueError)):
        transact(True)
    assert {str(p.relative_to(native.root)): p.read_bytes()
        for p in native.root.rglob("*") if p.is_file()} == snapshot
    # Explicit fixture-only reconciliation, never the production transaction.
    remote.rows[36]["status"] = "offline"
    if admission.exists():
        admission.rename(admission.with_suffix(".preserved"))
    transact(True)
    assert_commissioned(native, pair)
    assert len(os.listdir("/proc/self/fd")) == before_fds
    assert all(method == "GET" for method, _ in remote.calls)


# Complete recovery composition: actual Assembly/leases/transaction, with only
# root/host/provider/service observations supplied by the existing fixtures.
from test_swan_fleet_assembly import maintenance_ready, configured  # noqa: F401
from test_swan_fleet_work import controller, fleet_resources, scope  # noqa: F401
from test_swan_fleet_config import document, raw as policy_raw
from test_swan_fleet_install import pack, digest, assert_commissioned
import swan_fleet_assembly as assembly
import swan_fleet_config as config
import hashlib
import json
import shutil


@pytest.fixture
def composition(maintenance_ready, candidate, native, tmp_path, monkeypatch, request):
    f, p = maintenance_ready, maintenance_ready.policy
    role = replace(p.roles[0], name="family", unit="actions.runner.TonyRHouston-c-models.maple-family.service",
        cgroup=str(Path(p.roles[0].cgroup).parent) + "/actions.runner.TonyRHouston-c-models.maple-family.service")
    base = p.default
    default = assembly.default_daemon.activated.ActivatedPolicy(
        replace(base.docker, engine_version="29.1.3"), "docker.socket",
        base.host_context, base.cgroup_namespace, "/usr/lib/systemd/systemd", "e" * 64, "/init.scope")
    label_policy = labels.LabelPolicy("maple", (labels.RunnerBinding(
        36, "maple-family", "family", "staged",
        ("self-hosted", "Linux", "X64", "c-models-staged", "maple", "maple-family")),))
    p = replace(p, roles=(role,), listener_pins=(("family", p.listener_pins[0][1]),),
        private_daemons=(("family", p.private_daemons[0][1]),),
        resources=replace(p.resources, roles=(replace(p.resources.roles[0], name="family"),)),
        labels=label_policy, default=default)
    old_doc = json.loads(policy_raw(document(p)))
    del old_doc["assembly"]["default"]["policy"]["libnetwork_socket"]
    new_doc = deepcopy(old_doc)
    endpoint = "/var/run/docker/libnetwork/0123456789ab.sock"
    new_doc["assembly"]["default"]["policy"]["libnetwork_socket"] = endpoint
    new_doc["assembly"]["work"]["selection"].update(source_commit="b" * 40, mainline_commit="b" * 40)
    renewal = None
    if getattr(request, "param", None) == "post-maintenance":
        before, after = old_doc["assembly"], new_doc["assembly"]
        old_boot = "00000000-30f6-4e9c-88a0-70b0cb2976f8"
        renewal = {"old_boot_id": old_boot, "new_boot_id": after["resources"]["context"][0],
            "private_libnetwork_socket": "/run/cmf-family/exec/libnetwork/0123456789ab.sock",
            "nvidia_smi_sha256": after["foreign"]["nvidia_smi_sha256"],
            "driver_version": after["foreign"]["driver_version"],
            "memory_bytes": after["resources"]["memory_bytes"],
            "listener_policy_sha256": after["listener_pins"][0][1]["sha256"]}
        for doc in (before, after):
            daemon = doc["private_daemons"][0][1]
            daemon["exec_root"] = "/run/cmf-family/exec"
            daemon["docker"]["engine_version"] = "29.1.3"
            doc["listener_pins"][0][1]["path"] = "/etc/c-models-fleet/maple-launch-v2.json"
        for key in ("resources", "work", "foreign"):
            before[key]["context" if key == "resources" else "host_context"][0] = old_boot
        for daemon in (before["private_daemons"][0][1], before["default"]["policy"]):
            daemon["host_context"][0] = old_boot
            daemon["docker"]["boot_id"] = old_boot
        before["private_daemons"][0][1]["libnetwork_socket"] = (
            "/run/cmf-family/exec/libnetwork/abcdefabcdef.sock")
        after["private_daemons"][0][1]["libnetwork_socket"] = renewal["private_libnetwork_socket"]
        before["foreign"].update(nvidia_smi_sha256="a" * 64, driver_version="595.71.05")
        before["resources"]["memory_bytes"] -= 1
        launch_values = launcher_material(old_boot, renewal["new_boot_id"], namespaces={
            "pid": list(p.work.host_context[2]), "user": [2, 3], "cgroup": list(p.work.cgroup_namespace)})
        before["listener_pins"][0][1]["sha256"] = digest(launch_values[0])
        after["listener_pins"][0][1]["sha256"] = digest(launch_values[1])
        renewal["listener_policy_sha256"] = digest(launch_values[1])
    old_raw, new_raw = policy_raw(old_doc), policy_raw(new_doc)
    p = config.decode_policy(new_raw)
    github = InjectedGitHub(label_policy)
    monkeypatch.setattr(assembly.GhLabelAPI, "request", lambda self, *args: github.request(*args))
    inputs = tmp_path / "inputs"
    inputs.mkdir(mode=0o700)
    monkeypatch.setattr(commissioning, "INPUT_ROOT", str(inputs))
    monkeypatch.setattr(commissioning, "GATE_ROOT", p.state_root)
    pairs = []
    for generation, content, sha in (("old", old_raw, candidate.sha), ("new", new_raw, "b" * 40)):
        rows = dict(candidate.members)
        manifest = json.loads(candidate.artifact.manifest)
        manifest.update(source_commit=sha, policy_sha256=digest(content), python_profile="cmodels-opt-3.12")
        rows[install.MANIFEST_MEMBER] = commissioning._json(manifest)
        archive = pack(rows)
        (inputs / (generation + ".tar")).write_bytes(archive)
        (inputs / (generation + "-policy.json")).write_bytes(content)
        pairs.append(install.inspect_release(archive, expected_sha256=digest(archive), source_commit=sha))
    old, new = pairs
    binary = native.root / "opt/cmodels-python-3.12/bin/python3.12"
    binary.parent.mkdir(parents=True)
    for path in (native.root / "opt", binary.parent.parent, binary.parent):
        path.chmod(0o755)
    shutil.copyfile(native.binary, binary)
    binary.chmod(0o755)
    install.install_release(inputs / "old.tar", inputs / "old-policy.json",
        expected_archive_sha256=old.archive_sha256, source_commit=old.source_commit)
    unit = native.root / commissioning.STAGED_UNIT_PATH.lstrip("/")
    unit.parent.mkdir(parents=True)
    for path in (unit.parent, unit.parent.parent):
        path.chmod(0o755)
    unit.write_bytes(b"[Service]\nExecStartPre=/bin/false\nExecStart=/bin/false\n")
    unit.chmod(0o644)
    run = native.root / "run/c-models-fleet"
    run.mkdir(parents=True)
    run.parent.chmod(0o755)
    run.chmod(0o755)
    unit_row = {"Id": commissioning.STAGED_UNIT, "LoadState": "loaded", "ActiveState": "inactive",
        "SubState": "dead", "MainPID": "0", "ControlPID": "0", "Job": "", "NeedDaemonReload": "no",
        "FragmentPath": commissioning.STAGED_UNIT_PATH, "DropInPaths": "",
        "ExecStartPre": commissioning.DENIAL_PRE}
    family_row = {**unit_row, "Id": role.unit, "FragmentPath": "/etc/systemd/system/" + role.unit,
        "ExecStartPre": "", "ExecStart": "", "UnitFileState": "disabled"}
    original_tool = assembly.work_module.WorkController._tool
    manager_calls = []
    def tool(subject, name, argv):
        manager_calls.append((name, argv))
        if name == "ctl" and "show" in argv and argv[argv.index("show") + 1] == commissioning.STAGED_UNIT:
            return "".join(f"{key}={value}\n" for key, value in unit_row.items()).encode()
        if name == "ctl" and "show" in argv and argv[argv.index("show") + 1] == role.unit:
            fields = argv[-1].removeprefix("--property=").split(",")
            return "".join(f"{key}={family_row[key]}\n" for key in fields).encode()
        return original_tool(subject, name, argv)
    monkeypatch.setattr(assembly.work_module.WorkController, "_tool", tool)
    with FleetGate(Path(p.state_root), owner_uid=os.getuid()) as gate:
        gate._check_seal()
        info = os.fstat(gate._directory)
        gate_pin = {"root": str(gate.root), "directory": [info.st_dev, info.st_ino],
            "identities": {name: list(pair) for name, pair in gate._identities.items()}}
    def pins(delivery):
        return {key: getattr(delivery, key) for key in
            ("source_commit", "archive_sha256", "policy_sha256", "python_profile", "python_sha256")}
    files = {name: digest(content) for name, content in new.sources}
    files.update({name: "e" * 64 for name in
        ("swan_fleet_install.py", "swan_fleet_commissioning.py", "swan_fleet_recovery.py")})
    envelope = {"schema_version": 1, "recovery_source_commit": new.source_commit,
        "python_profile": new.python_profile, "python_sha256": new.python_sha256,
        "expires_at": int(assembly.time.time()) + 300, "files": files,
        "commissioning": {"schema_version": 1, "host": "maple", "runner_id": 36,
            "gate": gate_pin, "old": pins(old), "new": pins(new),
            "staged_unit_sha256": digest(unit.read_bytes()), "libnetwork_socket": endpoint}}
    if renewal is not None:
        envelope["commissioning"].update(schema_version=2, maintenance_pins=renewal,
            launcher=dict(zip(("old_policy_sha256", "new_policy_sha256", "old_unit_sha256",
                "new_unit_sha256"), map(digest, launch_values), strict=True)))
        for name, content in zip(("old-launch.json", "new-launch.json", "old-launch.service",
                "new-launch.service"), launch_values, strict=True):
            (inputs / name).write_bytes(content)
        for path, raw, mode in (("/etc/c-models-fleet/maple-launch-v2.json", launch_values[0], 0o600),
                ("/etc/systemd/system/" + role.unit, launch_values[2], 0o644)):
            target = native.root / path.lstrip("/")
            target.write_bytes(raw)
            target.chmod(mode)
    source = tmp_path / "held-recovery-source"
    source.write_bytes(b"unchanged source fixture")
    source.chmod(0o600)
    def source_check():
        assert source.read_bytes() == b"unchanged source fixture", "source custody lost"
    before = len(os.listdir("/proc/thread-self/fd"))
    yield {"envelope": envelope, "inputs": inputs, "pair": (old, new, old_raw, new_raw),
        "native": native, "policy": p, "github": github, "source_check": source_check,
        "source": source, "unit": unit, "unit_row": unit_row, "manager_calls": manager_calls,
        "family_row": family_row}
    assert len(os.listdir("/proc/thread-self/fd")) == before


def execute_composition(f, *, recover=False):
    return commissioning.commission(commissioning._json(f["envelope"]),
        source_check=f["source_check"], recover=recover)



@pytest.mark.parametrize("composition", ["post-maintenance"], indirect=True)
def test_postmaintenance_scope_composes_real_stopped_replacement(composition):
    result = execute_composition(composition)
    assert result["files_replaced"] is True
    assert result["services_started"] is False and result["labels_changed"] is False
    assert_commissioned(composition["native"], composition["pair"])
    assert all(method == "GET" for method, _ in composition["github"].calls)


@pytest.mark.parametrize("composition", ["post-maintenance"], indirect=True)
@pytest.mark.parametrize("fault", ["v1_with_pins", "v2_missing_pins", "null_pins", "extra_pin", "same_boot"])
def test_postmaintenance_scope_is_closed_before_host_action(composition, fault):
    f = composition
    scope = f["envelope"]["commissioning"]
    if fault == "v1_with_pins": scope["schema_version"] = 1
    elif fault == "v2_missing_pins": del scope["maintenance_pins"]
    elif fault == "null_pins": scope["maintenance_pins"] = None
    elif fault == "extra_pin": scope["maintenance_pins"]["automatic_refresh"] = True
    else: scope["maintenance_pins"]["old_boot_id"] = scope["maintenance_pins"]["new_boot_id"]
    with pytest.raises((ValueError, install.InstallUnavailable)):
        execute_composition(f)
    assert not f["github"].calls
    assert not (f["native"].root / commissioning.SOURCE_STAGE.lstrip("/")).exists()

def test_composition_holds_real_maintenance_during_all_three_exchanges(composition, monkeypatch):
    f, exchange, count = composition, commissioning._exchange_nodes, []
    def guarded(tree, left, right):
        with FleetGate(Path(f["policy"].state_root), owner_uid=os.getuid(), transition_timeout=0.02) as other:
            with pytest.raises(FleetBusy):
                other._lease(exclusive=False)
            with pytest.raises(FleetUnavailable):
                assembly.lifecycle.CoordinatorOwnership(other)
            with pytest.raises(FleetUnavailable, match="transition timeout"):
                other.resume(lambda: None)
        count.append(left)
        exchange(tree, left, right)
    monkeypatch.setattr(commissioning, "_exchange_nodes", guarded)
    result = execute_composition(f)
    assert len(count) == 3
    assert result["files_replaced"] is True and result["production_authority"] is False
    assert result["services_started"] is False and result["labels_changed"] is False
    assert_commissioned(f["native"], f["pair"])
    assert all(method == "GET" for method, _ in f["github"].calls)
    assert not any("start" in argv or "stop" in argv or name == "run" for name, argv in f["manager_calls"])
    assert not (f["native"].root / "run/c-models-fleet/admission.sock").exists()


@pytest.mark.parametrize("fault", ["gate_inode", "gate_seal", "source_join", "policy_pin", "scope_host",
    "runner_bool", "profile", "extra_scope", "unit_active", "unit_dropin", "unit_pre", "unit_file",
    "socket", "provider", "shared_lease"])
def test_composition_denies_before_staging_and_retains_inputs(composition, fault):
    f = composition
    scope_value = f["envelope"]["commissioning"]
    lease = gate = None
    if fault == "gate_inode": scope_value["gate"]["directory"][1] += 1
    elif fault == "gate_seal": scope_value["gate"]["identities"]["identity.json"][1] += 1
    elif fault == "source_join": f["envelope"]["files"]["swan_fleet_labels.py"] = "a" * 64
    elif fault == "policy_pin": scope_value["new"]["policy_sha256"] = "a" * 64
    elif fault == "scope_host": scope_value["host"] = "swan"
    elif fault == "runner_bool": scope_value["runner_id"] = True
    elif fault == "profile": f["envelope"]["python_profile"] = "system-usr-3.12"
    elif fault == "extra_scope": scope_value["automatic_resume"] = True
    elif fault == "unit_active": f["unit_row"]["ActiveState"] = "active"
    elif fault == "unit_dropin": f["unit_row"]["DropInPaths"] = "/tmp/unreviewed.conf"
    elif fault == "unit_pre": f["unit_row"]["ExecStartPre"] = ""
    elif fault == "unit_file": f["unit"].write_bytes(b"[Service]\nExecStart=/bin/true\n")
    elif fault == "socket": (f["native"].root / "run/c-models-fleet/admission.sock").symlink_to("/absent")
    elif fault == "provider": f["github"].rows[36]["status"] = "online"
    else:
        gate = FleetGate(Path(f["policy"].state_root), owner_uid=os.getuid())
        lease = gate._lease(exclusive=False)
    before = {p.name: p.read_bytes() for p in f["inputs"].iterdir()}
    try:
        with pytest.raises((ValueError, FleetUnavailable, FleetBusy)):
            execute_composition(f)
        if lease is not None:
            assert lease._descriptor is not None
        assert not (f["native"].root / commissioning.SOURCE_STAGE.lstrip("/")).exists()
        assert f["native"].manifest.read_bytes() == f["pair"][0].manifest
        assert {p.name: p.read_bytes() for p in f["inputs"].iterdir()} == before
    finally:
        if lease is not None: lease.close()
        if gate is not None: gate.close()


@pytest.mark.parametrize("prefix", [1, 2, 3])
def test_composition_late_source_loss_preserves_then_explicitly_recovers(composition, monkeypatch, prefix):
    f, exchange, count = composition, commissioning._exchange_nodes, []
    def changed(tree, left, right):
        exchange(tree, left, right)
        count.append(left)
        if len(count) == prefix:
            f["source"].write_bytes(b"source changed")
    with monkeypatch.context() as patch:
        patch.setattr(commissioning, "_exchange_nodes", changed)
        with pytest.raises(AssertionError, match="source custody"):
            execute_composition(f)
    assert len(count) == prefix
    assert (f["native"].root / commissioning.SOURCE_STAGE.lstrip("/") / "journal.json").is_file()
    f["source"].write_bytes(b"unchanged source fixture")  # Explicit fixture reconciliation only.
    result = execute_composition(f, recover=True)
    assert result["files_replaced"] is True
    assert_commissioned(f["native"], f["pair"])


def test_composition_owner_close_failure_never_returns_success(composition, monkeypatch):
    close = assembly.FleetAssembly.close
    def failed(subject):
        close(subject)
        raise OSError("close acknowledgement unavailable")
    monkeypatch.setattr(assembly.FleetAssembly, "close", failed)
    with pytest.raises(OSError, match="close acknowledgement"):
        execute_composition(composition)
    assert_commissioned(composition["native"], composition["pair"])


@pytest.mark.parametrize("changed_closure", [False, True])
def test_explicit_recovery_may_renew_expiry_without_changing_migration(composition, monkeypatch, changed_closure):
    f, exchange, count = composition, commissioning._exchange_nodes, []
    with monkeypatch.context() as patch:
        def expire_once(tree, left, right):
            exchange(tree, left, right)
            count.append(left)
            patch.setattr(assembly.time, "time", lambda: f["envelope"]["expires_at"] + 1)
        patch.setattr(commissioning, "_exchange_nodes", expire_once)
        with pytest.raises(FleetUnavailable, match="expired"):
            execute_composition(f)
    assert len(count) == 1
    # A newly independently pinned scope may renew ONLY the invocation deadline.
    # No renewal is inferred or written by production code.
    f["envelope"]["expires_at"] += 60
    if changed_closure:
        f["envelope"]["files"]["swan_fleet_install.py"] = "f" * 64
        journal = f["native"].root / commissioning.SOURCE_STAGE.lstrip("/") / "journal.json"
        held = journal.read_bytes()
        with pytest.raises(ValueError, match="journal binding"):
            execute_composition(f, recover=True)
        assert journal.read_bytes() == held
        return
    result = execute_composition(f, recover=True)
    assert result["files_replaced"] is True
    assert_commissioned(f["native"], f["pair"])



@pytest.fixture
def cold_composition(composition, tmp_path):
    """Serialize observations only; child executes retained production modules."""
    from test_swan_fleet_recovery import EXTRA, REPO
    f = composition
    for path in f["inputs"].iterdir():
        path.chmod(0o600)
    root = tmp_path / "protected-recovery"
    source = root / "source"
    source.mkdir(parents=True, mode=0o700)
    root.chmod(0o700)
    sources = dict(f["pair"][1].sources)
    sources.update({name: (REPO / "scripts" / name).read_bytes() for name in EXTRA})
    for name, raw in sources.items():
        (source / name).write_bytes(raw)
        (source / name).chmod(0o600)
    shutil.copyfile(f["native"].binary, root / "python")
    (root / "python").chmod(0o755)
    envelope = deepcopy(f["envelope"])
    envelope["files"] = {name: digest(raw) for name, raw in sources.items()}
    scope_path = root / "scope.json"
    scope_path.write_bytes(commissioning._json(envelope))
    scope_path.chmod(0o600)
    return f, root, envelope


def cold_invoke(cold, *, mode, stop_after=None, late="", scope_pin=None, expired=False):
    import subprocess
    from test_swan_fleet_recovery import COMPOSITION_CHILD
    f, root, envelope = cold
    raw = commissioning._json(envelope)
    facts = {"native": str(f["native"].root), "cgroup": str(assembly.work_module.groups._ROOT),
        "inputs": str(f["inputs"]), "unit_row": f["unit_row"], "runner": f["github"].rows[36],
        "mode": mode, "stop_after": stop_after, "late": late, "expires_at": envelope["expires_at"],
        "expired": expired}
    if envelope["commissioning"]["schema_version"] == 2:
        facts.update(family_row=f["family_row"], reload_error=f.get("reload_error", False),
            loaded_unit=f.get("loaded_unit", (f["inputs"] / "old-launch.service").read_bytes()).decode())
    return subprocess.run([sys.executable, "-I", "-B", "-S", "-c", COMPOSITION_CHILD,
        str(root / "source/swan_fleet_recovery.py"), str(root),
        digest(raw) if scope_pin is None else scope_pin, json.dumps(facts)],
        capture_output=True, timeout=45,
        env={**os.environ, "PYTHONPATH": str(root / "unreviewed")})



@pytest.mark.parametrize("composition", ["post-maintenance"], indirect=True)
def test_cold_postmaintenance_recovery_rejects_changed_renewal_scope(cold_composition):
    f, root, envelope = cold_composition
    interrupted = cold_invoke(cold_composition, mode="apply", stop_after=2)
    assert interrupted.returncode == 91, interrupted.stderr.decode()
    snapshot = retained_snapshot(f)
    pins = envelope["commissioning"]["maintenance_pins"]
    original = pins["driver_version"]
    pins["driver_version"] = "999.00.01"
    (root / "scope.json").write_bytes(commissioning._json(envelope))
    denied = cold_invoke(cold_composition, mode="recover")
    assert denied.returncode == 78 and denied.stdout == b"", denied.stderr.decode()
    assert retained_snapshot(f) == snapshot
    pins["driver_version"] = original
    (root / "scope.json").write_bytes(commissioning._json(envelope))
    recovered = cold_invoke(cold_composition, mode="recover")
    assert recovered.returncode == 0, recovered.stderr.decode()
    assert json.loads(recovered.stdout)["files_replaced"] is True
    assert_commissioned(f["native"], f["pair"])
    assert_gate_retained_and_drained(f)

def retained_snapshot(f):
    """Preserve file bytes and inode custody, but not ordinary read atimes."""
    paths = (f["native"].root, f["inputs"])
    snapshot = {}
    for root in paths:
        for path in (root, *root.rglob("*")):
            info = path.lstat()
            snapshot[str(path)] = (info.st_dev, info.st_ino, info.st_mode,
                path.read_bytes() if path.is_file() else None)
    gate = Path(f["policy"].state_root)
    for name in ("", *f["envelope"]["commissioning"]["gate"]["identities"]):
        path = gate / name
        info = path.stat()
        snapshot[str(path)] = (info.st_dev, info.st_ino, info.st_mode,
            path.read_bytes() if path.is_file() else None)
    return snapshot


def assert_gate_retained_and_drained(f):
    with FleetGate(Path(f["policy"].state_root), owner_uid=os.getuid()) as gate:
        commissioning._require_gate(gate, f["envelope"]["commissioning"]["gate"])
        assert gate.status() == {"drained": True, "leased": False}
        with gate._lease(exclusive=True):
            pass  # The exited child did not strand a kernel lease.


@pytest.mark.parametrize("stop_after", [1, 2, 3])
@pytest.mark.parametrize("renew_expiry", [False, True])
def test_cold_entry_recovers_each_crash_without_replacing_custody(cold_composition,
        stop_after, renew_expiry):
    f, root, envelope = cold_composition
    inputs = {p.name: p.read_bytes() for p in f["inputs"].iterdir()}
    interrupted = cold_invoke(cold_composition, mode="apply", stop_after=stop_after)
    assert interrupted.returncode == 91, interrupted.stderr.decode()
    assert interrupted.stdout == b""
    assert f"interrupted after exchange {stop_after}".encode() in interrupted.stderr
    assert_gate_retained_and_drained(f)
    journal = f["native"].root / commissioning.SOURCE_STAGE.lstrip("/") / "journal.json"
    held_journal = journal.read_bytes()
    snapshot = retained_snapshot(f)
    denied = cold_invoke(cold_composition, mode="apply")
    assert denied.returncode == 78 and denied.stdout == b"", denied.stderr.decode()
    assert retained_snapshot(f) == snapshot
    assert_gate_retained_and_drained(f)
    if renew_expiry:
        expired = cold_invoke(cold_composition, mode="recover", expired=True)
        assert expired.returncode == 78 and expired.stdout == b"", expired.stderr.decode()
        assert retained_snapshot(f) == snapshot
        old_pin = digest(commissioning._json(envelope))
        envelope["expires_at"] += 60
        (root / "scope.json").write_bytes(commissioning._json(envelope))
        # Renewal is never inferred: stale independent scope digest must deny.
        stale = cold_invoke(cold_composition, mode="recover", scope_pin=old_pin)
        assert stale.returncode == 78 and stale.stdout == b"", stale.stderr.decode()
        assert retained_snapshot(f) == snapshot
    recovered = cold_invoke(cold_composition, mode="recover")
    assert recovered.returncode == 0, recovered.stderr.decode()
    result = json.loads(recovered.stdout)
    assert result["files_replaced"] is True and result["production_authority"] is False
    assert result["services_started"] is False and result["labels_changed"] is False
    assert result["scope_sha256"] == digest(commissioning._json(envelope))
    assert journal.read_bytes() == held_journal
    assert {p.name: p.read_bytes() for p in f["inputs"].iterdir()} == inputs
    assert_commissioned(f["native"], f["pair"])
    assert_gate_retained_and_drained(f)
    # All pre-crash file generations still exist by inode and content; exchanges
    # only change their names. Completion may add its own receipt.
    held_files = {(dev, ino, mode, raw) for dev, ino, mode, raw in snapshot.values() if raw is not None}
    current_files = {(dev, ino, mode, raw) for dev, ino, mode, raw in retained_snapshot(f).values()
        if raw is not None}
    assert held_files <= current_files
    assert not (f["native"].root / "run/c-models-fleet/admission.sock").exists()


@pytest.mark.parametrize("late", ["", "comparison", "maintenance_exit", "owner_exit",
    "import_exit", "source_exit"])
def test_cold_entry_publishes_only_after_complete_cleanup(cold_composition, late):
    f, _, _ = cold_composition
    completed = cold_invoke(cold_composition, mode="apply", late=late)
    assert completed.returncode == (78 if late else 0), completed.stderr.decode()
    receipt = json.loads(completed.stderr.decode().split("fixture receipt: ")[1])
    if late:
        assert completed.stdout == b"", completed.stderr.decode()
        assert late in receipt["events"] and "publish" not in receipt["events"]
    else:
        assert completed.returncode == 0, completed.stderr.decode()
        assert json.loads(completed.stdout)["files_replaced"] is True
        assert receipt["events"][-1] == "publish"
    assert_commissioned(f["native"], f["pair"])
    assert_gate_retained_and_drained(f)
    snapshot = retained_snapshot(f)
    recovered = cold_invoke(cold_composition, mode="recover")
    assert recovered.returncode == 0, recovered.stderr.decode()
    assert retained_snapshot(f) == snapshot

# Fixed launcher preparation uses actual directory custody, kernel leases and
# renameat2. Host/provider/service observations are explicit fixture seams.
def launcher_material(old_boot, new_boot, *, namespaces=None):
    from test_swan_fleet_launch import launch_document
    old = launch_document()
    old.update(role="family", agent_name="maple-family")
    old["host_context"]["boot_id"] = old_boot
    if namespaces is not None: old["host_context"]["namespaces"] = namespaces
    new = deepcopy(old)
    new["host_context"]["boot_id"] = new_boot
    raws = (commissioning._json(old), commissioning._json(new))
    def unit(pin):
        command = (old["python"]["path"] + " -I -B -S /usr/local/libexec/c-models-fleet/"
            "swan_fleet_launch.py --policy /etc/c-models-fleet/maple-launch-v2.json --sha256 " + pin)
        return ("[Service]\nExecStartPre=+" + command + " --prepare-start\nExecStart="
            + command + "\n").encode()
    return (*raws, *(unit(digest(raw)) for raw in raws))


def test_launch_delta_accepts_only_the_fixed_boot_and_two_unit_arguments():
    values = launcher_material("00000000-30f6-4e9c-88a0-70b0cb2976f8",
        "00000000-9607-4abd-842e-ee44dfd48353")
    scope = {"maintenance_pins": {"old_boot_id": "00000000-30f6-4e9c-88a0-70b0cb2976f8",
        "new_boot_id": "00000000-9607-4abd-842e-ee44dfd48353",
        "listener_policy_sha256": digest(values[1])},
        "launcher": dict(zip(("old_policy_sha256", "new_policy_sha256",
            "old_unit_sha256", "new_unit_sha256"), map(digest, values), strict=True))}
    result = commissioning._validate_launch_delta(scope, *values)
    assert result.host_boot_id == scope["maintenance_pins"]["new_boot_id"]


@pytest.mark.parametrize("fault", ["extra_json", "wrong_boot", "namespace", "unit_extra",
    "wrong_argument", "duplicate_command", "outside_command", "hash", "join"])
def test_launch_delta_rejects_every_unapproved_change(fault):
    values = list(launcher_material("00000000-30f6-4e9c-88a0-70b0cb2976f8",
        "00000000-9607-4abd-842e-ee44dfd48353"))
    if fault in {"extra_json", "wrong_boot", "namespace"}:
        value = json.loads(values[1])
        if fault == "extra_json": value["home"] += "-changed"
        elif fault == "wrong_boot": value["host_context"]["boot_id"] = "00000000-23a6-490d-81cd-1913d954a7b9"
        else: value["host_context"]["namespaces"]["pid"][1] += 1
        values[1] = commissioning._json(value)
    elif fault == "unit_extra": values[3] += b"Environment=UNAPPROVED=1\n"
    elif fault == "wrong_argument": values[3] = values[3].replace(b"--prepare-start", b"--start")
    elif fault == "duplicate_command": values[2] += values[2].splitlines(keepends=True)[1]
    elif fault == "outside_command":
        values[2] = values[2].replace(b"ExecStart=", b"#ExecStart=")
        values[3] = values[3].replace(b"ExecStart=", b"#ExecStart=")
    scope = {"maintenance_pins": {"old_boot_id": "00000000-30f6-4e9c-88a0-70b0cb2976f8",
        "new_boot_id": "00000000-9607-4abd-842e-ee44dfd48353",
        "listener_policy_sha256": digest(values[1])},
        "launcher": dict(zip(("old_policy_sha256", "new_policy_sha256",
            "old_unit_sha256", "new_unit_sha256"), map(digest, values), strict=True))}
    if fault == "hash": scope["launcher"]["old_unit_sha256"] = "f" * 64
    elif fault == "join": scope["maintenance_pins"]["listener_policy_sha256"] = "f" * 64
    with pytest.raises((ValueError, assembly.launch.LaunchUnavailable)):
        commissioning._validate_launch_delta(scope, *values)


@pytest.fixture
def launch_composition(composition, monkeypatch):
    """Production transaction/locks; explicit native manager/context observations."""
    f = composition
    assert f["envelope"]["commissioning"]["schema_version"] == 2
    f["loaded_unit"] = (f["inputs"] / "old-launch.service").read_bytes()
    f["reloads"] = 0
    f["reload_error"] = False
    f["observed_context"] = f["policy"].work.host_context
    monkeypatch.setattr(assembly.service, "_host_context", lambda cfg: f["observed_context"])
    def tool(policy, argv, check, deadline):
        check()
        f["manager_calls"].append(("launch", argv))
        assert argv[:3] == ("/usr/bin/systemctl", "--system", "--no-ask-password")
        if argv[3:] == ("daemon-reload",):
            f["reloads"] += 1
            if f["reload_error"]:
                raise FleetUnavailable("injected reload failure")
            f["loaded_unit"] = (f["native"].root / commissioning.LAUNCH_UNIT_PATH.lstrip("/")).read_bytes()
            check()
            return b""
        assert argv[3] == "show"
        if argv[4] == commissioning.STAGED_UNIT:
            row = f["unit_row"]
        else:
            assert argv[4] == commissioning.LAUNCH_UNIT
            row = dict(f["family_row"])
            for key in ("ExecStartPre", "ExecStart"):
                command = next(line.partition("=")[2].lstrip("+")
                    for line in f["loaded_unit"].decode().splitlines() if line.startswith(key + "="))
                row[key] = ("{ path=" + command.split()[0] + " ; argv[]=" + command
                    + " ; ignore_errors=no ; start_time=[n/a] ; stop_time=[n/a] ; "
                    "pid=0 ; code=(null) ; status=0/0 }")
            installed = (f["native"].root / commissioning.LAUNCH_UNIT_PATH.lstrip("/")).read_bytes()
            if installed != f["loaded_unit"]:
                row["NeedDaemonReload"] = "yes"
        fields = argv[-1].removeprefix("--property=").split(",")
        check()
        return "".join(f"{key}={row[key]}\n" for key in fields).encode()
    monkeypatch.setattr(commissioning, "_launch_tool", tool)
    # The narrow prerequisite must never enter or counterfeit complete maintenance.
    monkeypatch.setattr(assembly.FleetAssembly, "__init__",
        lambda *args: pytest.fail("launcher preparation constructed FleetAssembly"))
    return f


def prepare_composition(f, *, recover=False):
    return commissioning.prepare_launch(commissioning._json(f["envelope"]),
        source_check=f["source_check"], recover=recover)


def assert_launch_prepared(f):
    for target, staged, before, after in (
            (commissioning.LAUNCH_PATH, commissioning.LAUNCH_STAGE + "/launch.json",
                "old-launch.json", "new-launch.json"),
            (commissioning.LAUNCH_UNIT_PATH, commissioning.LAUNCH_UNIT_STAGE + "/launch.service",
                "old-launch.service", "new-launch.service")):
        assert (f["native"].root / target.lstrip("/")).read_bytes() == (f["inputs"] / after).read_bytes()
        assert (f["native"].root / staged.lstrip("/")).read_bytes() == (f["inputs"] / before).read_bytes()
    assert f["native"].manifest.read_bytes() == f["pair"][0].manifest
    assert not (f["native"].root / commissioning.SOURCE_STAGE.lstrip("/")).exists()
    assert_gate_retained_and_drained(f)


@pytest.mark.parametrize("composition", ["post-maintenance"], indirect=True)
def test_prepare_launch_holds_real_original_locks_and_preserves_generations(launch_composition, monkeypatch):
    f, original, exchanged = launch_composition, commissioning._exchange_nodes, []
    def guarded(tree, left, right):
        with FleetGate(Path(f["policy"].state_root), owner_uid=os.getuid(), transition_timeout=0.02) as other:
            with pytest.raises(FleetBusy): other._lease(exclusive=False)
            with pytest.raises(FleetUnavailable): assembly.lifecycle.CoordinatorOwnership(other)
            with pytest.raises(FleetUnavailable, match="transition timeout"): other.resume(lambda: None)
        original(tree, left, right)
        exchanged.append(left)
    monkeypatch.setattr(commissioning, "_exchange_nodes", guarded)
    result = prepare_composition(f)
    assert exchanged == [commissioning.LAUNCH_PATH, commissioning.LAUNCH_UNIT_PATH]
    assert result["launcher_prepared"] is True and result["production_authority"] is False
    assert result["services_started"] is False and result["labels_changed"] is False
    assert f["reloads"] == 1
    assert all(method == "GET" for method, _ in f["github"].calls)
    assert_launch_prepared(f)


@pytest.mark.parametrize("composition", ["post-maintenance"], indirect=True)
@pytest.mark.parametrize("prefix", [0, 1, 2])
def test_prepare_launch_recovers_only_known_ordered_prefixes(launch_composition, monkeypatch, prefix):
    f, original, count = launch_composition, commissioning._exchange_nodes, 0
    def interrupted(tree, left, right):
        nonlocal count
        if prefix == 0: raise RuntimeError("fixture interruption")
        original(tree, left, right)
        count += 1
        if count == prefix: raise RuntimeError("fixture interruption")
    with monkeypatch.context() as patch:
        patch.setattr(commissioning, "_exchange_nodes", interrupted)
        with pytest.raises(RuntimeError, match="fixture interruption"): prepare_composition(f)
    snapshot = retained_snapshot(f)
    with pytest.raises((ValueError, OSError, FleetBusy)): prepare_composition(f)
    assert retained_snapshot(f) == snapshot
    assert_gate_retained_and_drained(f)
    f["envelope"]["expires_at"] += 10  # Only the independently pinned expiry may renew.
    result = prepare_composition(f, recover=True)
    assert result["launcher_prepared"] is True
    assert_launch_prepared(f)


@pytest.mark.parametrize("composition", ["post-maintenance"], indirect=True)
@pytest.mark.parametrize("fault", ["gate", "seal", "online", "busy", "label", "active", "enabled",
    "pid", "job", "dropin", "historical", "socket", "context", "expiry", "long_expiry",
    "source_join", "policy_pin", "launcher_pin", "extra_scope", "missing_launcher", "lease"])
def test_prepare_launch_denies_before_staging(launch_composition, monkeypatch, fault):
    f, scope = launch_composition, launch_composition["envelope"]["commissioning"]
    gate = lease = None
    if fault == "gate": scope["gate"]["directory"][1] += 1
    elif fault == "seal": scope["gate"]["identities"]["identity.json"][1] += 1
    elif fault in {"online", "busy"}: f["github"].rows[36]["status" if fault == "online" else "busy"] = "online" if fault == "online" else True
    elif fault == "label": f["github"].rows[36]["labels"] += label_rows({"on"})
    elif fault == "active": f["family_row"]["ActiveState"] = "active"
    elif fault == "enabled": f["family_row"]["UnitFileState"] = "enabled"
    elif fault == "pid": f["family_row"]["MainPID"] = "99"
    elif fault == "job": f["family_row"]["Job"] = "99"
    elif fault == "dropin": f["family_row"]["DropInPaths"] = "/tmp/extra.conf"
    elif fault == "historical": f["unit_row"]["ExecStartPre"] = ""
    elif fault == "socket": (f["native"].root / "run/c-models-fleet/admission.sock").symlink_to("/absent")
    elif fault == "context": f["observed_context"] = ("00000000-23a6-490d-81cd-1913d954a7b9", *f["policy"].work.host_context[1:])
    elif fault == "expiry": f["envelope"]["expires_at"] = int(assembly.time.time()) - 1
    elif fault == "long_expiry":
        moment = int(assembly.time.time())
        # Input decoding must not consume the one-second boundary under test.
        monkeypatch.setattr(assembly.time, "time", lambda: moment)
        f["envelope"]["expires_at"] = moment + 3601
    elif fault == "source_join": f["envelope"]["files"]["swan_fleet_labels.py"] = "a" * 64
    elif fault == "policy_pin": scope["new"]["policy_sha256"] = "f" * 64
    elif fault == "launcher_pin": scope["launcher"]["old_unit_sha256"] = "f" * 64
    elif fault == "extra_scope": scope["launcher"]["reset_gate"] = True
    elif fault == "missing_launcher": del scope["launcher"]
    else:
        gate = FleetGate(Path(f["policy"].state_root), owner_uid=os.getuid())
        lease = gate._lease(exclusive=False)
    snapshot = retained_snapshot(f)
    try:
        with pytest.raises((ValueError, FleetUnavailable, FleetBusy)): prepare_composition(f)
        assert retained_snapshot(f) == snapshot
        assert f["reloads"] == 0
    finally:
        if lease is not None: lease.close()
        if gate is not None: gate.close()


@pytest.mark.parametrize("composition", ["post-maintenance"], indirect=True)
@pytest.mark.parametrize("fault", ["scope", "journal", "inode", "bytes", "reorder"])
def test_prepare_launch_refuses_unknown_recovery_without_more_writes(launch_composition, monkeypatch, fault):
    f, exchange = launch_composition, commissioning._exchange_nodes
    def stop(tree, left, right):
        exchange(tree, left, right)
        raise RuntimeError("fixture interruption")
    with monkeypatch.context() as patch:
        patch.setattr(commissioning, "_exchange_nodes", stop)
        with pytest.raises(RuntimeError): prepare_composition(f)
    journal = f["native"].root / commissioning.LAUNCH_STAGE.lstrip("/") / "journal.json"
    if fault == "scope": f["envelope"]["files"]["swan_fleet_recovery.py"] = "f" * 64
    elif fault == "journal": journal.write_bytes(b"{}\n")
    elif fault == "inode":
        target = f["native"].root / commissioning.LAUNCH_PATH.lstrip("/")
        raw, mode = target.read_bytes(), target.stat().st_mode & 0o777
        target.rename(target.with_suffix(".retained"))
        target.write_bytes(raw)
        target.chmod(mode)
    elif fault == "bytes":
        (f["native"].root / commissioning.LAUNCH_PATH.lstrip("/")).write_bytes(b"changed")
    else:
        value = json.loads(journal.read_bytes())
        value["slots"]["unit"]["old"], value["slots"]["unit"]["new"] = (
            value["slots"]["unit"]["new"], value["slots"]["unit"]["old"])
        journal.write_bytes(commissioning._json(value))
    snapshot = retained_snapshot(f)
    with pytest.raises((ValueError, FleetUnavailable)): prepare_composition(f, recover=True)
    assert retained_snapshot(f) == snapshot
    assert f["reloads"] == 0


@pytest.mark.parametrize("composition", ["post-maintenance"], indirect=True)
def test_prepare_launch_reload_failure_retains_11_and_recovers_reload_only(launch_composition, monkeypatch):
    f = launch_composition
    f["reload_error"] = True
    with pytest.raises(FleetUnavailable, match="reload failure"): prepare_composition(f)
    assert_launch_prepared(f)
    assert f["reloads"] == 1
    f["reload_error"] = False
    monkeypatch.setattr(commissioning, "_exchange_nodes", lambda *args: pytest.fail("recovery re-exchanged prefix11"))
    assert prepare_composition(f, recover=True)["launcher_prepared"] is True
    assert f["reloads"] == 2
    assert_launch_prepared(f)


@pytest.mark.parametrize("composition", ["post-maintenance"], indirect=True)
@pytest.mark.parametrize("fault", ["source", "drain", "drain_inode", "unlock", "online", "socket", "deadline"])
def test_prepare_launch_guard_loss_after_exchange_never_returns_success(launch_composition, monkeypatch, fault):
    f, exchange = launch_composition, commissioning._exchange_nodes
    def changed(tree, left, right):
        exchange(tree, left, right)
        if fault == "source": f["source"].write_bytes(b"changed")
        elif fault == "drain": (Path(f["policy"].state_root) / "drain").unlink()
        elif fault == "drain_inode":
            marker = Path(f["policy"].state_root) / "drain"
            marker.rename(marker.with_suffix(".retained"))
            marker.write_bytes(b"drain\n")
            marker.chmod(0o600)
        elif fault == "unlock":
            import fcntl
            inode = (Path(f["policy"].state_root) / "work.lock").stat().st_ino
            for name in os.listdir("/proc/thread-self/fd"):
                try: info = os.fstat(int(name))
                except OSError: continue
                if info.st_ino == inode: fcntl.flock(int(name), fcntl.LOCK_UN)
        elif fault == "online": f["github"].rows[36]["status"] = "online"
        elif fault == "socket": (f["native"].root / "run/c-models-fleet/admission.sock").symlink_to("/absent")
        else: monkeypatch.setattr(assembly.time, "time", lambda: f["envelope"]["expires_at"] + 1)
    monkeypatch.setattr(commissioning, "_exchange_nodes", changed)
    with pytest.raises((ValueError, AssertionError, FleetUnavailable, FleetBusy)): prepare_composition(f)
    assert f["reloads"] == 0
    assert (f["native"].root / commissioning.LAUNCH_PATH.lstrip("/")).read_bytes() == (f["inputs"] / "new-launch.json").read_bytes()
    assert (f["native"].root / commissioning.LAUNCH_UNIT_PATH.lstrip("/")).read_bytes() == (f["inputs"] / "old-launch.service").read_bytes()


@pytest.mark.parametrize("composition", ["post-maintenance"], indirect=True)
@pytest.mark.parametrize("fault", ["pending_reload", "wrong_loaded_hash", "owner_close", "tree_close"])
def test_prepare_launch_final_or_cleanup_failure_never_acknowledges(launch_composition, monkeypatch, fault):
    f = launch_composition
    if fault in {"pending_reload", "wrong_loaded_hash"}:
        original = commissioning._launch_tool
        def tool(policy, argv, check, deadline):
            raw = original(policy, argv, check, deadline)
            if f["reloads"] and "show" in argv and argv[4] == commissioning.LAUNCH_UNIT:
                if fault == "pending_reload":
                    return raw.replace(b"NeedDaemonReload=no", b"NeedDaemonReload=yes")
                return raw.replace(f["envelope"]["commissioning"]["launcher"]["new_policy_sha256"].encode(), b"f" * 64)
            return raw
        monkeypatch.setattr(commissioning, "_launch_tool", tool)
    else:
        kind = assembly.lifecycle.CoordinatorOwnership if fault == "owner_close" else install._Tree
        close = kind.close
        def failed(subject):
            close(subject)
            raise OSError("injected close failure")
        monkeypatch.setattr(kind, "close", failed)
    with pytest.raises((ValueError, OSError, FleetUnavailable, FleetBusy)): prepare_composition(f)
    assert f["reloads"] == 1
    assert_launch_prepared(f)


@pytest.mark.parametrize("composition", ["post-maintenance"], indirect=True)
def test_prepare_launch_prejournal_partial_staging_is_preserved_for_reconciliation(launch_composition, monkeypatch):
    f, publish = launch_composition, install._Tree.publish
    def interrupted(tree, path, raw, mode):
        if path == commissioning.LAUNCH_STAGE + "/journal.json":
            raise RuntimeError("fixture interruption before journal")
        return publish(tree, path, raw, mode)
    with monkeypatch.context() as patch:
        patch.setattr(install._Tree, "publish", interrupted)
        with pytest.raises(RuntimeError, match="before journal"): prepare_composition(f)
    snapshot = retained_snapshot(f)
    with pytest.raises((ValueError, OSError)): prepare_composition(f, recover=True)
    assert retained_snapshot(f) == snapshot
    assert f["reloads"] == 0
    assert_gate_retained_and_drained(f)


@pytest.mark.parametrize("composition", ["post-maintenance"], indirect=True)
@pytest.mark.parametrize("fault", ["", "wrong_pin", "forbidden_action"])
def test_launch_manager_uses_held_pinned_native_binary_without_running_it(composition, monkeypatch, fault):
    """Real protected systemctl ELF/hash; only subprocess execution is injected."""
    f, query, custody_calls = composition, [], []
    path = Path("/usr/bin/systemctl")
    policy = replace(f["policy"], work=replace(f["policy"].work,
        systemctl_sha256=digest(path.read_bytes()) if fault != "wrong_pin" else "f" * 64))
    deadline = assembly.time.monotonic() + 5
    def observe(fd, argv, budget, limit):
        assert os.fstat(fd).st_ino == path.stat().st_ino
        assert budget.deadline <= deadline and limit == 16384
        query.append(argv)
        return b""
    monkeypatch.setattr(assembly.work_module.queries, "_query", observe)
    argv = ("/usr/bin/systemctl", "--system", "--no-ask-password",
        "start" if fault == "forbidden_action" else "daemon-reload")
    if fault:
        with pytest.raises((ValueError, FleetUnavailable)):
            commissioning._launch_tool(policy, argv, lambda: custody_calls.append(True), deadline)
        assert not query
    else:
        assert commissioning._launch_tool(policy, argv, lambda: custody_calls.append(True), deadline) == b""
        assert query == [argv] and len(custody_calls) >= 3


@pytest.mark.parametrize("composition", ["post-maintenance"], indirect=True)
@pytest.mark.parametrize("prefix", [1, 2])
def test_cold_launcher_preparation_recovers_prefix_with_full_input_custody(cold_composition, prefix):
    f, root, envelope = cold_composition
    original = retained_snapshot(f)
    interrupted = cold_invoke(cold_composition, mode="prepare-launch", stop_after=prefix)
    assert interrupted.returncode == 91 and interrupted.stdout == b"", interrupted.stderr.decode()
    assert_gate_retained_and_drained(f)
    snapshot = retained_snapshot(f)
    denied = cold_invoke(cold_composition, mode="prepare-launch")
    assert denied.returncode == 78 and denied.stdout == b"", denied.stderr.decode()
    assert retained_snapshot(f) == snapshot
    # Only the independently authenticated deadline may change across recovery.
    envelope["expires_at"] += 30
    (root / "scope.json").write_bytes(commissioning._json(envelope))
    recovered = cold_invoke(cold_composition, mode="recover-launch")
    assert recovered.returncode == 0, recovered.stderr.decode()
    result = json.loads(recovered.stdout)
    assert result["launcher_prepared"] is True and result["production_authority"] is False
    assert result["services_started"] is False and result["labels_changed"] is False
    assert result["scope_sha256"] == digest(commissioning._json(envelope))
    assert_launch_prepared(f)
    held_files = {(device, inode, mode, raw) for device, inode, mode, raw in original.values() if raw is not None}
    current_files = {(device, inode, mode, raw) for device, inode, mode, raw in retained_snapshot(f).values() if raw is not None}
    assert held_files <= current_files


@pytest.mark.parametrize("composition", ["post-maintenance"], indirect=True)
def test_cold_launcher_reload_failure_preserves_11_until_explicit_retry(cold_composition):
    f, _, _ = cold_composition
    f["reload_error"] = True
    failed = cold_invoke(cold_composition, mode="prepare-launch")
    assert failed.returncode == 78 and failed.stdout == b"", failed.stderr.decode()
    assert_launch_prepared(f)
    snapshot = retained_snapshot(f)
    f["reload_error"] = False
    recovered = cold_invoke(cold_composition, mode="recover-launch")
    assert recovered.returncode == 0, recovered.stderr.decode()
    assert json.loads(recovered.stdout)["launcher_prepared"] is True
    assert retained_snapshot(f) == snapshot


@pytest.mark.parametrize("composition", ["post-maintenance"], indirect=True)
@pytest.mark.parametrize("late", ["", "preparation_exit", "import_exit", "source_exit"])
def test_cold_launcher_never_publishes_before_complete_cleanup(cold_composition, late):
    f, _, _ = cold_composition
    completed = cold_invoke(cold_composition, mode="prepare-launch", late=late)
    assert completed.returncode == (78 if late else 0), completed.stderr.decode()
    receipt = json.loads(completed.stderr.decode().split("fixture receipt: ")[1])
    if late:
        assert completed.stdout == b"" and "publish" not in receipt["events"]
        assert late in receipt["events"]
    else:
        assert json.loads(completed.stdout)["launcher_prepared"] is True
        assert receipt["events"][-1] == "publish"
    assert_launch_prepared(f)
