import json
import sqlite3

import judge_supervisor as sup


def make(tmp_path, jobs):
    path = tmp_path / "queue.sqlite3"
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE jobs (number INTEGER, run TEXT, inventory TEXT, phase TEXT, result TEXT, error TEXT)")
    for i, (phase, ids) in enumerate(jobs):
        recs = [{"id": x, "domain": "english", "candidate": {"instruction": x, "response": "a", "evidence": "e"}} for x in ids]
        db.execute("INSERT INTO jobs VALUES (?,?,?,?,NULL,NULL)", (i, f"run-{i}", json.dumps({"records": recs}), phase))
    db.commit()
    db.close()
    return path


def test_remaining_excludes_done_and_reviewed_only(tmp_path):
    q = make(tmp_path, [("done", ["a", "b"]), ("reviewed", ["c"]), ("held", ["d"]), ("queued", ["e"])])
    assert sup.remaining_ids(list("abcdef"), [q]) == ["d", "e", "f"]


def test_release_plan_keeps_batches_that_have_a_remote_result(tmp_path):
    q = make(tmp_path, [("held", ["a", "b"]), ("inflight", ["c"]), ("done", ["d"])])
    release, keep = sup.release_plan(q, {"run-0"})
    assert [r[2] for r in release] == ["c"] and [r[2] for r in keep] == ["a", "b"]
    assert release[0][1] == sup.claim_key({"domain": "english", "candidate": {"instruction": "c", "response": "a", "evidence": "e"}})


def test_phases_of_a_missing_queue_is_empty(tmp_path):
    assert sup.phases(tmp_path / "none.sqlite3") == {}
    assert sup.phases(make(tmp_path, [("done", ["a"]), ("held", ["b"])])) == {"done": 1, "held": 1}


def test_released_batches_do_not_count_as_held_again(tmp_path):
    q = make(tmp_path, [("held", ["a"]), ("done", ["b"])])
    with sqlite3.connect(q) as db:
        db.execute("UPDATE jobs SET phase='released' WHERE phase IN ('held','inflight')")
    assert sup.phases(q) == {"released": 1, "done": 1}
    assert sup.rows_by_phase(q, ("held", "inflight")) == []
    assert sup.remaining_ids(["a", "b", "c"], [q]) == ["a", "c"]


def test_meter_cycle_writes_usage_rows_and_logs_the_spend_per_row(tmp_path, monkeypatch):
    q = make(tmp_path, [("done", ["a", "b"])])
    calls = [{"run": "run-0", "phase": "review-batch", "rows": 8, "stdin_chars": 30000, "api_input": 20000,
              "cache_read": 0, "output": 4000, "usd": 0.16},
             {"run": "run-0", "phase": "independent-solve-batch", "rows": 8, "stdin_chars": 3000, "api_input": 4000,
              "cache_read": 0, "output": 1000, "usd": 0.04}]
    monkeypatch.setattr(sup, "remote_usage", lambda root, runs: calls)
    sup.meter_cycle({}, tmp_path, 3, q, {"remote_root": "/x"})
    lines = [json.loads(l) for l in (tmp_path / "usage.jsonl").read_text().splitlines()]
    assert len(lines) == 2 and lines[0]["cycle"] == 3
    log = (tmp_path / "supervisor.log").read_text()
    assert "0.0250 per row" in log and "3625 tokens per row" in log
