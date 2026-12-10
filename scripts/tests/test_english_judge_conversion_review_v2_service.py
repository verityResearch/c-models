"""Fixed outer service command; no service is started."""

import pytest
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import english_judge_conversion_review_v2_service as service


@pytest.mark.parametrize("fault", [None, "launch", "marker", "status", "present", "cleanup", "duplicate", "same_pid", "bad_group"])
def test_death_probe_requires_precleanup_evidence(monkeypatch, fault):
    calls = []
    unit = "cmodels-synthetic-supervisor-" + "a" * 32 + ".service"
    monkeypatch.setattr(service.sys, "platform", "linux")
    monkeypatch.setattr(service.os, "geteuid", lambda: 0)
    monkeypatch.setattr(service, "synthetic_service_command", lambda: (unit, ["launch"]))
    def run(command, **kwargs):
        calls.append(command[0])
        assert kwargs["timeout"] == (75 if command == ["launch"] else 5)
        assert "capture_output" not in kwargs and kwargs["env"]["LC_ALL"] == "C"
        if command == ["launch"]:
            if fault == "launch":
                raise OSError("launch")
            marker = {"kind": "synthetic_worker_death_ready", "worker_pid": 123, "child_pid": 124,
                      "child_identity": {"starttime": 456, "proc_device": 12, "proc_inode": 789},
                      "group": f"/sys/fs/cgroup/system.slice/{unit}/cmodels-synthetic-" + "b" * 32, "production_authority": False}
            if fault == "same_pid":
                marker["child_pid"] = marker["worker_pid"]
            if fault == "bad_group":
                marker["group"] += "/.."
            payload = json.dumps(marker)
            if fault == "duplicate":
                payload = payload[:-1] + ', "production_authority": false}'
            return SimpleNamespace(returncode=9, stdout="{}" if fault == "marker" else payload)
        return SimpleNamespace(returncode=0, stdout="Result=signal\nExecMainCode=2\nExecMainStatus=" +
                               ("15" if fault == "status" else "9") + "\nMainPID=0\nControlGroup=\n")
    monkeypatch.setattr(service, "run_bounded_diagnostic", run)
    def observe(pid):
        if pid != 124:
            return {"starttime": 123, "proc_device": 12, "proc_inode": 345}
        raise FileNotFoundError("fixture child absent")
    monkeypatch.setattr(service, "observe_process_identity", observe)
    monkeypatch.setattr(Path, "exists", lambda path: fault == "present")
    def cleanup(name):
        calls.append("cleanup")
        if fault == "cleanup":
            raise RuntimeError("cleanup")
    monkeypatch.setattr(service, "_cleanup_unit", cleanup)
    if fault:
        with pytest.raises((RuntimeError, OSError)):
            service.run_worker_death_probe()
    else:
        assert service.run_worker_death_probe()["production_authority"] is False
    assert calls[-1] == "cleanup"


def test_fixed_service_contract():
    unit, command = service.synthetic_service_command()
    assert unit.startswith("cmodels-synthetic-supervisor-") and unit.endswith(".service")
    assert command[:2] == ["/usr/bin/systemd-run", "--unit=" + unit]
    for setting in ["Delegate=yes", "KillMode=control-group", "SendSIGKILL=yes", "RuntimeMaxSec=60s",
                    "TimeoutStopSec=5s", "MemoryMax=768M", "TasksMax=16", "CPUQuota=25%", "Type=exec"]:
        assert setting in command
    assert "--pipe" in command and "--wait" in command
    assert command[-1].endswith("/audits/english_judge_synthetic_service_worker.py")
    assert command[-4:-1] == ["-I", "-B", "-S"]


def test_no_caller_command_or_policy():
    with pytest.raises(TypeError):
        cast(Any, service.synthetic_service_command)("/arbitrary")


def test_unique_owned_service_names():
    assert service.synthetic_service_command()[0] != service.synthetic_service_command()[0]


@pytest.mark.parametrize("reused", [False, True, "inode_churn"])
@pytest.mark.parametrize("view", ["same", "missing", "changed", "inode_churn"])
def test_original_child_identity_not_bare_reused_pid(monkeypatch, reused, view):
    unit = "cmodels-synthetic-supervisor-" + "a" * 32 + ".service"
    identity = {"starttime": 456, "proc_device": 12, "proc_inode": 789}
    marker = {"kind": "synthetic_worker_death_ready", "worker_pid": 123, "child_pid": 124,
              "child_identity": identity,
              "group": f"/sys/fs/cgroup/system.slice/{unit}/cmodels-synthetic-" + "b" * 32,
              "production_authority": False}
    monkeypatch.setattr(service.sys, "platform", "linux")
    monkeypatch.setattr(service.os, "geteuid", lambda: 0)
    monkeypatch.setattr(service, "synthetic_service_command", lambda: (unit, ["launch"]))
    outputs = iter([SimpleNamespace(returncode=9, stdout=json.dumps(marker)),
                    SimpleNamespace(returncode=0, stdout="Result=signal\nExecMainCode=2\nExecMainStatus=9\nMainPID=0\nControlGroup=\n")])
    monkeypatch.setattr(service, "run_bounded_diagnostic", lambda *args, **kwargs: next(outputs))
    monkeypatch.setattr(Path, "exists", lambda path: path == Path("/proc/124"))
    self_reads = 0
    def observe(pid):
        nonlocal self_reads
        if pid != 124:
            self_reads += 1
            if view == "missing":
                raise FileNotFoundError("fixture proc unavailable")
            return dict(identity, proc_device=13 if view == "changed" else 12,
                        proc_inode=789 + self_reads if view == "inode_churn" else 789)
        if reused == "inode_churn":
            return dict(identity, proc_inode=790)
        return dict(identity, starttime=457) if reused else identity
    monkeypatch.setattr(service, "observe_process_identity", observe)
    cleanup = []
    monkeypatch.setattr(service, "_cleanup_unit", lambda name: cleanup.append(name))
    if view in {"missing", "changed"}:
        with pytest.raises(RuntimeError, match="proc view"):
            service.run_worker_death_probe()
    elif reused is True:
        result = service.run_worker_death_probe()
        assert result["child_absent"] is True
        assert result["child_absence_scope"] == "original_process_identity"
    else:
        with pytest.raises(RuntimeError, match="descendants"):
            service.run_worker_death_probe()
    assert cleanup == [unit]


@pytest.mark.parametrize("fault", ["missing", "not_object", "extra", "bool", "negative", "zero_start",
                                  "zero_inode", "float", "oversized", "read_denied", "late_view", "child_view"])
def test_worker_identity_faults_never_release_report(monkeypatch, fault):
    unit = "cmodels-synthetic-supervisor-" + "a" * 32 + ".service"
    identity = {"starttime": 456, "proc_device": 12, "proc_inode": 789}
    marker = {"kind": "synthetic_worker_death_ready", "worker_pid": 123, "child_pid": 124,
              "child_identity": identity,
              "group": f"/sys/fs/cgroup/system.slice/{unit}/cmodels-synthetic-" + "b" * 32,
              "production_authority": False}
    if fault == "missing":
        marker.pop("child_identity")
    elif fault == "not_object":
        marker["child_identity"] = []
    elif fault == "extra":
        identity["extra"] = 1
    elif fault in {"bool", "negative", "zero_start", "float", "oversized"}:
        identity["starttime"] = {"bool": True, "negative": -1, "zero_start": 0,
                                 "float": 1.5, "oversized": 2**64}[fault]
    elif fault == "zero_inode":
        identity["proc_inode"] = 0
    outputs = iter([SimpleNamespace(returncode=9, stdout=json.dumps(marker)),
                    SimpleNamespace(returncode=0, stdout="Result=signal\nExecMainCode=2\nExecMainStatus=9\nMainPID=0\nControlGroup=\n")])
    monkeypatch.setattr(service.sys, "platform", "linux")
    monkeypatch.setattr(service.os, "geteuid", lambda: 0)
    monkeypatch.setattr(service, "synthetic_service_command", lambda: (unit, ["launch"]))
    monkeypatch.setattr(service, "run_bounded_diagnostic", lambda *args, **kwargs: next(outputs))
    monkeypatch.setattr(Path, "exists", lambda path: False)
    self_queries = 0
    def observe(pid):
        nonlocal self_queries
        if pid == 124:
            if fault == "read_denied":
                raise PermissionError("fixture cannot observe child")
            if fault == "child_view":
                return dict(identity, proc_device=13)
            raise FileNotFoundError("fixture child absent")
        self_queries += 1
        return dict(identity, proc_device=13 if fault == "late_view" and self_queries == 2 else 12)
    monkeypatch.setattr(service, "observe_process_identity", observe)
    cleanup = []
    monkeypatch.setattr(service, "_cleanup_unit", lambda name: cleanup.append(name))
    with pytest.raises(RuntimeError):
        service.run_worker_death_probe()
    assert cleanup == [unit]
