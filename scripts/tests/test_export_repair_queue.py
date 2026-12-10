import json
import sqlite3

import export_repair_queue as q


def make_db(path, rows):
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE jobs (number INTEGER, run TEXT, inventory TEXT, phase TEXT, result TEXT, error TEXT)")
    for i, (phase, outcomes, records) in enumerate(rows):
        db.execute("INSERT INTO jobs VALUES (?,?,?,?,?,NULL)",
                   (i, f"run-{i}", json.dumps({"records": records}), phase, json.dumps({"outcomes": outcomes})))
    db.commit()
    db.close()


def rec(i):
    return {"id": f"r{i}", "domain": "english", "candidate": {"instruction": f"q{i}", "response": "a", "evidence": "e"}}


def test_only_repair_verdicts_from_finished_jobs_are_queued_once(tmp_path):
    verdict = {"verdict": "repair", "reason": "step 2 is wrong",
               "semantic_checks": {"explanation_validity": {"status": "fail", "evidence": "step 2 off by one"},
                                   "task_sufficiency": {"status": "pass", "evidence": "ok"}}}
    make_db(tmp_path / "a.sqlite3", [
        ("done", [{"id": "r1", "status": "judge_repair", "verdict": verdict}, {"id": "r2", "status": "judge_accept"}],
         [rec(1), rec(2)]),
        ("held", [{"id": "r3", "status": "judge_repair", "verdict": verdict}], [rec(3)]),
        ("reviewed", [{"id": "r1", "status": "judge_repair", "verdict": verdict}], [rec(1)])])
    rows = q.collect([tmp_path / "a.sqlite3"])
    assert [r["id"] for r in rows] == ["r1"]
    assert rows[0]["state"] == "deferred" and rows[0]["repair_model"] is None
    assert rows[0]["feedback"]["failed_checks"] == {"explanation_validity": "step 2 off by one"}
