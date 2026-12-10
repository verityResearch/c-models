import subprocess

import continue_frontier_history as c


def fake(output, raises=False):
    def run(*a, **k):
        if raises:
            raise subprocess.TimeoutExpired("ssh", 1)
        return subprocess.CompletedProcess(a, 0, stdout=output, stderr="")
    return run


def test_probe_is_false_when_the_window_is_exhausted_or_access_disabled(monkeypatch):
    for text in ("You've hit your session limit · resets 4am", "Your organization has disabled Claude access", ""):
        monkeypatch.setattr(c.subprocess, "run", fake(text))
        assert c.claude_available() is False


def test_probe_is_true_on_a_normal_reply_and_false_on_transport_errors(monkeypatch):
    monkeypatch.setattr(c.subprocess, "run", fake("ok\n"))
    assert c.claude_available() is True
    monkeypatch.setattr(c.subprocess, "run", fake("", raises=True))
    assert c.claude_available() is False


def test_remote_root_check_retries_a_transient_ssh_failure(monkeypatch):
    calls = []

    def run(*a, **k):
        calls.append(1)
        code = 255 if len(calls) < 3 else 0
        return subprocess.CompletedProcess(a, code, stdout="abc123\n", stderr="")

    monkeypatch.setattr(c.subprocess, "run", run)
    monkeypatch.setattr(c.time, "sleep", lambda s: None)
    c.verify_remote_root({"remote_root": "/tmp", "remote_commit": "abc123"})
    assert len(calls) == 3


def test_drill_file_forces_unavailable_without_a_call(monkeypatch, tmp_path):
    flag = tmp_path / "FORCE"
    monkeypatch.setenv("CMODELS_CLAUDE_UNAVAILABLE_FILE", str(flag))

    def boom(*a, **k):
        raise AssertionError("no call may be made while the drill file exists")

    flag.write_text("")
    monkeypatch.setattr(c.subprocess, "run", boom)
    assert c.claude_available() is False
    flag.unlink()
    monkeypatch.setattr(c.subprocess, "run", fake("ok\n"))
    assert c.claude_available() is True
