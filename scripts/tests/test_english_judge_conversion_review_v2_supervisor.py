"""Synthetic composition order; all privileged operations injected."""

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys

import pytest

import english_judge_conversion_review_v2_supervisor as supervisor


MARKER = b'{"kind":"synthetic_bootstrap_reached","production_authority":false,"runtime_enrolled":false}\n'


def test_fixed_bootstrap_emits_exact_false_authority_marker():
    bootstrap = Path(__file__).resolve().parents[1] / "audits" / "english_judge_synthetic_bootstrap.py"
    result = subprocess.run([sys.executable, "-I", "-B", "-S", str(bootstrap)],
                            capture_output=True, timeout=5, check=False,
                            env={"LC_ALL": "C"})
    assert result.returncode == 0
    assert (result.stdout, result.stderr) == (MARKER, b"")


@pytest.mark.parametrize("fault", [None, "attach", "resume", "capture", "reap", "group_cleanup", "postflight", "stdin", "pipe1", "pipe2", "close:4", "close:5", "close:6", "close:7", "close:8", "malformed", "authority", "stderr"])
def test_bytes_withheld_until_all_cleanup(monkeypatch, fault):
    calls = []
    def step(name):
        calls.append(name)
        if fault == name:
            raise RuntimeError(name)
    @contextmanager
    def snapshot(*args):
        step("snapshot")
        try:
            yield 3
        finally:
            step("postflight")
    @contextmanager
    def group():
        step("group")
        try:
            yield Path("/owned")
        finally:
            step("group_cleanup")
    @contextmanager
    def child(*args):
        step("fork")
        try:
            yield 123, 9
        finally:
            step("reap")
    monkeypatch.setattr(supervisor, "sealed_synthetic_snapshot", snapshot)
    monkeypatch.setattr(supervisor, "owned_synthetic_descendants", group)
    monkeypatch.setattr(supervisor, "owned_synthetic_fork", child)
    monkeypatch.setattr(supervisor, "os", SimpleNamespace(**vars(supervisor.os)))
    def opened(*args):
        step("stdin")
        return 4
    monkeypatch.setattr(supervisor.os, "open", opened)
    pipes = iter([(5, 6), (7, 8)])
    pipe_count = 0
    def pipe(flags):
        nonlocal pipe_count
        pipe_count += 1
        step(f"pipe{pipe_count}")
        return next(pipes)
    monkeypatch.setattr(supervisor.os, "pipe2", pipe, raising=False)
    monkeypatch.setattr(supervisor.os, "close", lambda fd: step(f"close:{fd}"))
    monkeypatch.setattr(supervisor, "attach_stopped_child", lambda *args: step("attach"))
    monkeypatch.setattr(supervisor.signal, "pidfd_send_signal", lambda *args: step("resume"), raising=False)
    def capture(*args):
        step("capture")
        if fault == "malformed":
            return b"private", b""
        if fault == "authority":
            return MARKER.replace(b"false", b"true", 1), b""
        if fault == "stderr":
            return MARKER, b"unexpected diagnostic"
        return MARKER, b""
    monkeypatch.setattr(supervisor, "capture_synthetic_child", capture)
    if fault:
        with pytest.raises((RuntimeError, ValueError)):
            supervisor.run_synthetic_snapshot("/fixture", ())
    else:
        assert supervisor.run_synthetic_snapshot("/fixture", ()) == (MARKER, b"")
    assert calls.index("group_cleanup") < calls.index("postflight")
    if fault not in {"stdin", "pipe1", "pipe2"}:
        assert calls.index("reap") < calls.index("group_cleanup")
    expected_fds = [] if fault == "stdin" else [4] if fault == "pipe1" else [4, 5, 6] if fault == "pipe2" else list(range(4, 9))
    for fd in range(4, 9):
        assert calls.count(f"close:{fd}") == int(fd in expected_fds)
    if fault == "attach":
        assert "resume" not in calls and "capture" not in calls
