"""Injected fork ownership; no privileged child execution."""

import pytest
from types import SimpleNamespace

import english_judge_conversion_review_v2_fork as fork


@pytest.mark.parametrize("fault", [None, "close_write", "read", "eof", "close_read", "dup", "stop", "exec"])
def test_child_gate_failures_never_fall_through(monkeypatch, fault):
    monkeypatch.setattr(fork, "os", SimpleNamespace(**vars(fork.os)))
    calls = []
    def step(name, result=None):
        calls.append(name)
        if fault == name:
            raise OSError(name)
        return result
    monkeypatch.setattr(fork.os, "close", lambda fd: step("close_write" if fd == 11 else "close_read"))
    monkeypatch.setattr(fork.os, "read", lambda *args: step("read", b"" if fault == "eof" else b"G"))
    monkeypatch.setattr(fork.os, "dup2", lambda *args: step("dup"))
    monkeypatch.setattr(fork.os, "getpid", lambda: 123)
    monkeypatch.setattr(fork.os, "kill", lambda *args: step("stop"))
    monkeypatch.setattr(fork, "exec_synthetic_child_or_exit", lambda fd: step("exec"))
    def leave(code):
        assert code == 70
        raise SystemExit(code)
    monkeypatch.setattr(fork.os, "_exit", leave)
    with pytest.raises(SystemExit):
        fork._child_gate(3, 4, 5, 6, 10, 11)
    if fault in {"close_write", "read", "eof", "close_read", "dup", "stop"}:
        assert "exec" not in calls
    if fault is None:
        assert calls == ["close_write", "read", "close_read", "dup", "dup", "dup", "stop", "exec"]


@pytest.mark.parametrize("fault", [None, "fork", "pidfd", "write", "body", "cleanup", "close:10", "close:11"])
def test_parent_ownership_failure_paths(monkeypatch, fault):
    calls = []
    monkeypatch.setattr(fork.sys, "platform", "linux")
    monkeypatch.setattr(fork.os, "getresuid", lambda: (0, 0, 0))
    monkeypatch.setattr(fork.os, "listdir", lambda path: ["1"])
    monkeypatch.setattr(fork.signal, "getsignal", lambda sig: fork.signal.SIG_DFL)
    monkeypatch.setattr(fork.os, "fstat", lambda fd: None)
    monkeypatch.setattr(fork.os, "pipe2", lambda flags: (10, 11), raising=False)
    def step(name, value=None):
        calls.append(name)
        if name == fault:
            raise OSError(name)
        return value
    monkeypatch.setattr(fork.os, "fork", lambda: step("fork", 123))
    monkeypatch.setattr(fork.os, "pidfd_open", lambda *args: step("pidfd", 12), raising=False)
    monkeypatch.setattr(fork.os, "write", lambda *args: step("write", 1))
    monkeypatch.setattr(fork.os, "close", lambda fd: step(f"close:{fd}"))
    monkeypatch.setattr(fork, "kill_and_reap_child", lambda fd: step("cleanup"))
    monkeypatch.setattr(fork, "_reap_unreleased_child", lambda pid: calls.append("reap_unreleased"))
    def run():
        with fork.owned_synthetic_fork(3, 4, 5, 6) as child:
            assert child == (123, 12)
            step("body")
    if fault:
        with pytest.raises(OSError):
            run()
    else:
        run()
    if fault in {"pidfd", "close:10"}:
        assert calls.index("close:11") < calls.index("reap_unreleased")
        assert "write" not in calls
    elif fault != "fork":
        assert "cleanup" in calls and calls[-1] == "close:12"
    assert "close:10" in calls and "close:11" in calls
    assert calls.count("close:10") == 1 and calls.count("close:11") == 1
