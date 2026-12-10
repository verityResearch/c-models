"""Tier0 tests for generate_bounded_batch (subprocess stubbed)."""
import hashlib
import json
import os
import subprocess
import sys
import types

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import generate_bounded_batch as gbb  # noqa: E402

SHA = "a" * 40


def _fake_helpers():
    def write(path, payload):
        with open(path, "w") as fh:
            json.dump(payload, fh)

    def sha(path):
        with open(path, "rb") as fh:
            return hashlib.sha256(fh.read()).hexdigest()
    return types.SimpleNamespace(_atomic_write_json=write, _file_sha256=sha)


class Runner:
    def __init__(self, head=SHA, porcelain="", worker_rc=0, timeout=False):
        self.head, self.porcelain = head, porcelain
        self.worker_rc, self.timeout = worker_rc, timeout
        self.workers = []

    def __call__(self, cmd, **kw):
        if cmd[:1] == ["git"]:
            out = self.head if "rev-parse" in cmd else self.porcelain
            return subprocess.CompletedProcess(cmd, 0, out + "\n", "")
        self.workers.append((cmd, kw))
        if self.timeout:
            raise subprocess.TimeoutExpired(cmd, kw["timeout"])
        out = cmd[cmd.index("--out") + 1]
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "candidates_0.jsonl"), "w") as fh:
            fh.write("{}\n")
        return subprocess.CompletedProcess(cmd, self.worker_rc)


def _run(tmp_path, monkeypatch, runner, *extra):
    monkeypatch.setattr(gbb, "_HELPERS", _fake_helpers())
    out = str(tmp_path / "out")
    rc = gbb.main(["--pinned-sha", SHA, "--out", out, "--families", "0,1,2",
                   "--skip-families", "1", "--dupe-root", "d",
                   "--auto-complexity", *extra], run=runner)
    receipt = os.path.join(out, "execution_receipt.json")
    data = None
    if os.path.exists(receipt):
        with open(receipt) as fh:
            data = json.load(fh)
    return rc, data


def test_success_writes_unverified_receipt(tmp_path, monkeypatch):
    r = Runner()
    rc, data = _run(tmp_path, monkeypatch, r)
    assert rc == 0 and data["ok"] and data["verification"] == "UNVERIFIED"
    assert data["pinned_sha"] == SHA
    assert [w["family_index"] for w in data["workers"]] == [0, 1, 2]
    assert data["workers"][1]["skipped"]
    assert len(r.workers) == 2
    cmd, kw = r.workers[0]
    assert cmd[cmd.index("--family-index") + 1] == "0"
    assert "--auto-complexity" in cmd and "--dupe-root" in cmd
    assert kw["timeout"] == 3600.0 and callable(kw["preexec_fn"])
    assert "candidates_0.jsonl" in data["workers"][0]["outputs"]


def test_refuses_dirty_tree(tmp_path, monkeypatch):
    r = Runner(porcelain=" M x.py")
    rc, data = _run(tmp_path, monkeypatch, r)
    assert rc == 2 and data is None and not r.workers


def test_refuses_sha_mismatch(tmp_path, monkeypatch):
    r = Runner(head="b" * 40)
    rc, data = _run(tmp_path, monkeypatch, r)
    assert rc == 2 and data is None and not r.workers


def test_nonzero_and_timeout_fail_closed(tmp_path, monkeypatch):
    rc, data = _run(tmp_path, monkeypatch, Runner(worker_rc=3))
    assert rc == 1 and not data["ok"]
    rc, data = _run(tmp_path, monkeypatch, Runner(timeout=True))
    assert rc == 1 and data["workers"][0]["timed_out"]


def test_extra_args_passthrough(tmp_path, monkeypatch):
    r = Runner()
    _run(tmp_path, monkeypatch, r, "--", "--per-file", "5")
    assert r.workers[0][0][-2:] == ["--per-file", "5"]


def test_timeout_kills_whole_process_group(tmp_path):
    import time
    marker = tmp_path / "grandchild_alive"
    grandchild = tmp_path / "grandchild.py"
    grandchild.write_text("import time, pathlib, sys\ntime.sleep(3)\npathlib.Path(sys.argv[1]).write_text('x')\n")
    parent = tmp_path / "parent.py"
    parent.write_text("import subprocess, sys, time\n"
                      "subprocess.Popen([sys.executable, sys.argv[1], sys.argv[2]])\n"
                      "time.sleep(30)\n")
    with pytest.raises(subprocess.TimeoutExpired):
        gbb._run_group([sys.executable, str(parent), str(grandchild), str(marker)],
                       timeout=1, preexec_fn=lambda: None)
    time.sleep(4)
    assert not marker.exists()
