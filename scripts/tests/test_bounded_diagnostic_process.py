"""Owned ordinary-process capture; no system service or privileged launch."""

import os
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

import bounded_diagnostic_process as process


@pytest.fixture
def owned(monkeypatch):
    launch = subprocess.Popen
    children = []

    def start(*args, **kwargs):
        child = launch(*args, **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(process.subprocess, "Popen", start)
    yield children
    for child in children:
        try:
            assert child.poll() is not None
            assert child.stdout.closed and child.stderr.closed
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)


def query(source: str, timeout: float = 2) -> subprocess.CompletedProcess[str]:
    return process.run_bounded_diagnostic(
        [sys.executable, "-I", "-B", "-S", "-c", source], timeout=timeout,
        env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"},
    )


@pytest.mark.skipif(os.name != "posix", reason="POSIX pipe fixture")
@pytest.mark.parametrize("size", [0, 1, 4095, 4096])
def test_exact_byte_limits_and_nonzero_status(owned, size):
    result = query(f"import os; os.write(1,b'a'*{size}); os.write(2,b'b'*{size}); raise SystemExit(7)")
    assert result.returncode == 7
    assert (result.stdout, result.stderr) == ("a" * size, "b" * size)


@pytest.mark.skipif(os.name != "posix", reason="POSIX pipe fixture")
@pytest.mark.parametrize("descriptor", [1, 2])
@pytest.mark.parametrize("payload", ["b'x'*4097", "'é'.encode()*2049"])
def test_byte_overflow_kills_and_reaps_owned_query(owned, descriptor, payload):
    with pytest.raises(RuntimeError, match="output oversized"):
        query(f"import os,time; os.write({descriptor},{payload}); time.sleep(30)")
    assert len(owned) == 1


@pytest.mark.skipif(os.name != "posix", reason="POSIX pipe fixture")
@pytest.mark.parametrize("source", ["import time; time.sleep(30)",
                                   "import os,time; os.close(1); os.close(2); time.sleep(30)",
                                   "import os,time\nwhile True:\n os.write(1,b'x'); time.sleep(.01)"])
def test_deadline_covers_streaming_and_post_eof_lifetime(owned, source):
    began = time.monotonic()
    with pytest.raises(RuntimeError, match="timed out"):
        query(source, timeout=.2)
    assert time.monotonic() - began < 5


@pytest.mark.skipif(os.name != "posix", reason="POSIX pipe fixture")
def test_closed_environment_and_stdin(owned, monkeypatch):
    monkeypatch.setenv("CMODELS_CAPTURE_SENTINEL", "not-forwarded")
    result = query("import os,sys; assert 'CMODELS_CAPTURE_SENTINEL' not in os.environ; assert sys.stdin.read()==''")
    assert result.returncode == 0 and result.stdout == result.stderr == ""


@pytest.mark.skipif(os.name != "posix", reason="POSIX pipe fixture")
def test_invalid_utf8_never_returns_replacement_evidence(owned):
    with pytest.raises(UnicodeDecodeError):
        query("import os; os.write(1,b'\\xff')")


@pytest.mark.parametrize("timeout", [True, False, None, "5", 0, -1, 76, float("nan"), float("inf")])
def test_invalid_deadline_rejected_before_launch(monkeypatch, timeout):
    monkeypatch.setattr(process, "os", SimpleNamespace(**dict(vars(os), name="posix")))
    monkeypatch.setattr(process.subprocess, "Popen", lambda *a, **k: pytest.fail("invalid deadline launched"))
    with pytest.raises(ValueError):
        query("pass", timeout=timeout)


def test_unsupported_platform_has_no_buffered_fallback(monkeypatch):
    monkeypatch.setattr(process, "os", SimpleNamespace(**dict(vars(os), name="nt")))
    monkeypatch.setattr(process.subprocess, "Popen", lambda *a, **k: pytest.fail("unsupported platform launched"))
    with pytest.raises(RuntimeError, match="POSIX"):
        query("pass")


@pytest.mark.skipif(os.name != "posix", reason="owned cleanup-query pipe fixture")
@pytest.mark.parametrize("fault", [None, ("stop", 1), ("stop", 2), ("show", 1), ("show", 2),
                                  ("reset-failed", 1), ("reset-failed", 2)])
def test_all_cleanup_queries_have_real_stream_bounds(monkeypatch, fault):
    from audits.probe_english_judge_supervisor import _cleanup_unit

    launch = subprocess.Popen
    children = []
    actions = []
    def start(command, **kwargs):
        assert command[0] == "/usr/bin/systemctl" and command[2] == "fixture.service"
        action = command[1]
        actions.append(action)
        stdout = b"LoadState=loaded\nActiveState=inactive\nMainPID=0\nControlGroup=\n" if action == "show" else b""
        stderr = b""
        if fault and action == fault[0]:
            if fault[1] == 1:
                stdout = b"x" * 4097
            else:
                stderr = b"x" * 4097
        child = launch([sys.executable, "-I", "-B", "-S", "-c",
                        f"import os; os.write(1,{stdout!r}); os.write(2,{stderr!r})"], **kwargs)
        children.append(child)
        return child
    monkeypatch.setattr(subprocess, "Popen", start)
    if fault:
        with pytest.raises(RuntimeError, match="output oversized"):
            _cleanup_unit("fixture.service")
        assert actions[-1] == fault[0]
    else:
        _cleanup_unit("fixture.service")
        assert actions == ["stop", "show", "reset-failed"]
    for child in children:
        assert child.poll() is not None and child.stdout.closed and child.stderr.closed
