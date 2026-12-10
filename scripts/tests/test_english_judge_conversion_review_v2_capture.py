"""Bounded capture with real pipes and injected child-status observation."""

import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

import english_judge_conversion_review_v2_capture as capture


@pytest.mark.skipif(sys.platform != "linux", reason="Linux pidfd capture fixture")
def test_real_child_capture_preserves_reaping():
    child = subprocess.Popen([sys.executable, "-I", "-B", "-S", "-c",
                              "import os; os.write(1,b'result'); os.write(2,b'diagnostic')"],
                             stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    descriptor = None
    try:
        descriptor = os.pidfd_open(child.pid)
        assert capture.capture_synthetic_child(descriptor, child.stdout.fileno(), child.stderr.fileno()) == (
            b"result", b"diagnostic")
        # Capture deliberately left terminal status available to the owner.
        observed = os.waitid(os.P_PIDFD, descriptor, os.WEXITED | os.WNOWAIT)
        assert observed.si_code == os.CLD_EXITED and observed.si_status == 0
        assert child.wait(timeout=5) == 0
    finally:
        if child.returncode is None:
            child.kill()
            child.wait(timeout=5)
        if descriptor is not None:
            os.close(descriptor)
        child.stdout.close()
        child.stderr.close()


@pytest.mark.parametrize("boundary", ["eof_without_exit", "exit_without_eof"])
def test_one_completion_boundary_is_insufficient(monkeypatch, boundary):
    out_read, out_write = os.pipe()
    err_read, err_write = os.pipe()
    monkeypatch.setattr(capture.os, "P_PIDFD", 3, raising=False)
    monkeypatch.setattr(capture.os, "waitid", lambda *args:
                        None if boundary == "eof_without_exit" else SimpleNamespace(si_code=os.CLD_EXITED, si_status=0))
    ticks = iter([0, 0, 0, 20])
    monkeypatch.setattr(capture.time, "monotonic", lambda: next(ticks))
    if boundary == "eof_without_exit":
        os.close(out_write)
        os.close(err_write)
    try:
        with pytest.raises(RuntimeError, match="timed out"):
            capture.capture_synthetic_child(99, out_read, err_read)
    finally:
        os.close(out_read)
        os.close(err_read)
        if boundary == "exit_without_eof":
            os.close(out_write)
            os.close(err_write)


@pytest.mark.parametrize("descriptors", [(True, 4, 5), (3, 3, 4), (3, 4, 4), (2, 4, 5), (3, -1, 5)])
def test_bad_handles_reject_before_io(descriptors):
    with pytest.raises(ValueError):
        capture.capture_synthetic_child(*descriptors)


@pytest.mark.parametrize("fault", [None, "status", "timeout", "oversized"])
def test_capture_requires_eof_and_terminal_status(monkeypatch, fault):
    out_read, out_write = os.pipe()
    err_read, err_write = os.pipe()
    monkeypatch.setattr(capture.os, "P_PIDFD", 3, raising=False)
    def status(*args):
        assert args[2] & os.WNOWAIT
        return None if fault == "timeout" else SimpleNamespace(
            si_code=os.CLD_KILLED if fault == "status" else os.CLD_EXITED, si_status=0)
    monkeypatch.setattr(capture.os, "waitid", status)
    ticks = iter([0, 20]) if fault == "timeout" else None
    if ticks:
        monkeypatch.setattr(capture.time, "monotonic", lambda: next(ticks))
    if fault == "oversized":
        monkeypatch.setattr(capture, "_OUTPUT_LIMIT", 2)
    try:
        os.write(out_write, b"result")
        os.write(err_write, b"diagnostic")
        os.close(out_write)
        os.close(err_write)
        if fault:
            with pytest.raises(RuntimeError):
                capture.capture_synthetic_child(99, out_read, err_read)
        else:
            assert capture.capture_synthetic_child(99, out_read, err_read) == (b"result", b"diagnostic")
    finally:
        os.close(out_read)
        os.close(err_read)
