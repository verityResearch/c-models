import json
import sqlite3

from migrate_english_core_dedup import migrate


def record(identity, frame):
    return {"id": identity, "domain": "english", "origins": [{"id": identity}],
            "candidate": {
                "instruction": f"Scenario frame: {frame}. Identify the logical fallacy.",
                "response": f"Ad Hominem. This conclusion is stated for the {frame} scenario frame.",
                "evidence": f"Speaker attack. This conclusion is stated for the {frame} scenario frame."}}


def test_migration_removes_only_queued_aliases(tmp_path):
    path = tmp_path / "queue.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE jobs (number INTEGER PRIMARY KEY, inventory TEXT, phase TEXT)")
        for number, phase, records in [
            (1, "done", [record("representative", "harbor / editor")]),
            (2, "held", [record("held", "forest / reviewer")]),
            (3, "queued", [record("queued", "river / analyst"),
                            {"id": "unique", "domain": "english", "origins": [{"id": "unique"}],
                             "candidate": {"instruction": "Is Q true?", "response": "Yes",
                                           "evidence": "Q is given."}}]),
        ]:
            db.execute("INSERT INTO jobs VALUES (?,?,?)",
                       (number, json.dumps({"records": records}), phase))
    preview = migrate(path, apply=False)
    assert preview["queued_records_removed"] == 1
    assert preview["aliases_by_phase"] == {"held": 1, "queued": 1}
    applied = migrate(path, apply=True)
    assert applied["queued_records_removed"] == 1
    with sqlite3.connect(path) as db:
        held = json.loads(db.execute("SELECT inventory FROM jobs WHERE number=2").fetchone()[0])
        queued = json.loads(db.execute("SELECT inventory FROM jobs WHERE number=3").fetchone()[0])
        assert [row["id"] for row in held["records"]] == ["held"]
        assert [row["id"] for row in queued["records"]] == ["unique"]
        assert queued["mechanical_duplicates_removed"] == 1
        assert db.execute("SELECT count(*) FROM dedupe_aliases").fetchone()[0] == 2
