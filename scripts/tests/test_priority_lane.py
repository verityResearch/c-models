import json

import priority_lane as L


def _rig(tmp_path, monkeypatch, open_chunks=0, running=True):
    logs = tmp_path / "logs"
    pool = logs / "pool"
    pool.mkdir(parents=True)
    (pool / "priority-keys.json").write_text("[\"k\"]")
    (logs / "judge-supervisor-a").mkdir()
    monkeypatch.setattr(L, "LOGS", logs)
    monkeypatch.setattr(L, "POOL", pool)
    monkeypatch.setattr(L, "STATE", logs / "pl" / "state.json")
    calls = []
    active = ["judge-supervisor-a"] if running else []
    monkeypatch.setattr(L, "units", lambda pattern="judge-supervisor-*": list(active))
    monkeypatch.setattr(L, "controller_running", lambda: bool(running and active))

    class R:
        def __init__(self, out): self.stdout, self.stderr, self.returncode = out, "", 0

    def fake_sh(cmd):
        calls.append(cmd)
        if "status" in cmd:
            return R(json.dumps({"priority_open": {"chunks": open_chunks, "rows": 40 * open_chunks}}))
        if any("pool_refeed" in c for c in cmd):
            return R("{}\nstarted judge-supervisor-prio0101 with 24 workers on 5 rows\n")
        if "start" in cmd:
            active.append(cmd[-1])
        return R("")
    monkeypatch.setattr(L, "sh", fake_sh)
    return logs, calls, active


def test_waits_for_the_analyzer_while_priority_chunks_are_open(tmp_path, monkeypatch):
    _rig(tmp_path, monkeypatch, open_chunks=2)
    assert "still working" in L.step()


def test_drains_then_starts_then_restores(tmp_path, monkeypatch):
    logs, calls, active = _rig(tmp_path, monkeypatch)
    assert L.step() == "draining the running judge supervisors"
    assert (logs / "judge-supervisor-a" / "STOP").read_text() == "prio"
    active.clear()                                    # the drained supervisor exited; the controller lock is free
    assert "started judge-supervisor-prio0101" in L.step()
    assert L.load()["prio_unit"] == "judge-supervisor-prio0101"
    active.append("judge-supervisor-prio0101")
    assert L.step() == "priority supervisor running"
    active.remove("judge-supervisor-prio0101")        # the priority supervisor finished
    assert "restarted" in L.step()
    assert not (logs / "judge-supervisor-a" / "STOP").exists()
    assert any(c[-1] == "judge-supervisor-a" and "start" in c for c in calls)
    assert L.step() == "nothing new in the priority lane"
