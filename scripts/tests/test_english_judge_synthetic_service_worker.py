"""Injected worker-death fixture: no signals or service changes occur."""

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

import audits.english_judge_synthetic_service_worker as worker


@pytest.mark.parametrize("fault", ["prepare", "pidfd", "attach", "resume", "child_exited", "membership", "identity", "identity_exit", "self_kill"])
def test_worker_never_announces_before_attached(monkeypatch, capsys, fault):
    calls = []
    def step(name):
        calls.append(name)
        if name == fault:
            raise RuntimeError(name)
    monkeypatch.setattr(worker, "prepare_synthetic_worker", lambda: step("prepare"))
    @contextmanager
    def group():
        yield Path("/owned")
    monkeypatch.setattr(worker, "owned_synthetic_descendants", group)
    child = SimpleNamespace(pid=123, returncode=None, kill=lambda: calls.append("kill"), wait=lambda **kw: calls.append("wait"))
    monkeypatch.setattr(worker.subprocess, "Popen", lambda *a, **kw: child)
    monkeypatch.setattr(worker, "os", SimpleNamespace(**vars(worker.os)))
    def opened(*args):
        step("pidfd")
        return 9
    monkeypatch.setattr(worker.os, "pidfd_open", opened, raising=False)
    monkeypatch.setattr(worker.os, "close", lambda fd: calls.append("close"))
    monkeypatch.setattr(worker.os, "getpid", lambda: 456)
    def observe(*args):
        return SimpleNamespace(si_code=1) if fault == "child_exited" or (fault == "identity_exit" and "identity" in calls) else None
    monkeypatch.setattr(worker.os, "waitid", observe)
    monkeypatch.setattr(worker.os, "P_PIDFD", 3, raising=False)
    monkeypatch.setattr(Path, "read_text", lambda *args, **kwargs: "999\n" if fault == "membership" else "123\n")
    monkeypatch.setattr(worker.os, "kill", lambda *args: step("self_kill"))
    monkeypatch.setattr(worker, "attach_stopped_child", lambda *args: step("attach"))
    monkeypatch.setattr(worker.signal, "pidfd_send_signal", lambda *args: step("resume"), raising=False)
    monkeypatch.setattr(worker, "kill_and_reap_child", lambda fd: calls.append("reap"))
    def identity(pid):
        step("identity")
        return {"starttime": 456, "proc_device": 12, "proc_inode": 789}
    monkeypatch.setattr(worker, "observe_process_identity", identity)
    with pytest.raises(RuntimeError):
        worker.run_worker_death_fixture()
    output = capsys.readouterr().out
    assert bool(output) == (fault == "self_kill")
    if output:
        assert '"child_identity": {"proc_device": 12, "proc_inode": 789, "starttime": 456}' in output
    if fault == "pidfd":
        assert calls[-2:] == ["kill", "wait"]
    elif fault != "prepare":
        assert calls[-2:] == ["reap", "close"]
