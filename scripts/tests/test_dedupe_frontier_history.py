import hashlib
import json
import sqlite3

from dedupe_frontier_history import build


def test_full_catalog_tracks_core_and_raw_aliases(tmp_path):
    source_file = tmp_path / "english.jsonl"
    frame = lambda name: {"instruction": f"Scenario frame: {name}. Is P true?",
                          "response": f"Yes. This conclusion is stated for the {name} scenario frame.",
                          "evidence": "P is given."}
    raw_rows = [frame("harbor / editor"), frame("forest / reviewer"), frame("harbor / editor")]
    source_file.write_text("".join(json.dumps(row) + "\n" for row in raw_rows))
    source = tmp_path / "source.sqlite3"
    with sqlite3.connect(source) as db:
        db.executescript("CREATE TABLE candidates(id TEXT PRIMARY KEY,domain TEXT,candidate TEXT);"
                         "CREATE TABLE files(path TEXT PRIMARY KEY,domain TEXT,sha256 TEXT,bytes INTEGER,rows INTEGER,issues TEXT);")
        for number, row in enumerate(raw_rows[:2]):
            db.execute("INSERT INTO candidates VALUES (?,?,?)",
                       (str(number), "english", json.dumps(row)))
        data = source_file.read_bytes()
        db.execute("INSERT INTO files VALUES (?,?,?,?,?,?)", (str(source_file), "english",
            hashlib.sha256(data).hexdigest(), len(data), 3, "{}"))
    result = build(source, tmp_path / "catalog.sqlite3")
    assert result["projected_candidates"] == 2
    assert result["projected_representatives"] == 1
    assert result["projected_aliases_by_domain"] == {"english": 1}
    assert result["raw_rows"] == 3
    assert result["raw_aliases"] == 1
