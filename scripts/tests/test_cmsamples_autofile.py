import json
import sqlite3
import subprocess

import pytest

import cmsamples_autofile as af


def make_repo(tmp_path):
    bare = tmp_path / "origin.git"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(bare)], check=True)
    repo = tmp_path / "repo"
    subprocess.run(["git", "clone", "-q", str(bare), str(repo)], check=True)
    (repo / "catalog").mkdir()
    (repo / "catalog" / "catalog.jsonl").write_text("")
    for cmd in (["config", "user.email", "t@t"], ["config", "user.name", "t"], ["add", "-A"],
                ["commit", "-q", "-m", "init", "--allow-empty"], ["push", "-q", "origin", "HEAD:main"],
                ["branch", "-u", "origin/main"]):
        subprocess.run(["git", "-C", str(repo), *cmd], check=True, capture_output=True)
    return repo


def config(tmp_path, repo, dbs=()):
    return {"repo": str(repo), "key": "K", "databases": [str(d) for d in dbs], "state_dir": str(tmp_path / "state")}


def test_dirty_clone_is_refused_without_touching_anything(tmp_path):
    repo = make_repo(tmp_path)
    (repo / "stray.txt").write_text("x")
    assert af.run_once(config(tmp_path, repo)) == 3
    assert json.loads((tmp_path / "state" / "status.json").read_text())["state"] == "repository_not_clean"


def test_no_accepted_rows_is_idle(tmp_path):
    repo = make_repo(tmp_path)
    db = tmp_path / "a.sqlite3"
    sqlite3.connect(db).execute("CREATE TABLE accepted_samples (sample_sha256 TEXT, binding TEXT, nonce TEXT, record BLOB, owner_signature BLOB)").connection.commit()
    assert af.run_once(config(tmp_path, repo, [db])) == 0
    assert json.loads((tmp_path / "state" / "status.json").read_text())["state"] == "idle"


def test_invalid_signature_rows_are_skipped_not_filed(tmp_path):
    repo = make_repo(tmp_path)
    db = tmp_path / "a.sqlite3"
    c = sqlite3.connect(db)
    c.execute("CREATE TABLE accepted_samples (sample_sha256 TEXT, binding TEXT, nonce TEXT, record BLOB, owner_signature BLOB)")
    c.execute("INSERT INTO accepted_samples VALUES ('s','b','n',?,?)", (b'{"accepted": true}', b"bad"))
    c.commit()
    assert af.run_once(config(tmp_path, repo, [db])) == 0
    st = json.loads((tmp_path / "state" / "status.json").read_text())
    assert st["state"] == "idle" and st["skipped_invalid"] == 1


def test_locked_key_waits_and_reports(tmp_path, monkeypatch):
    repo = make_repo(tmp_path)
    monkeypatch.setattr(af, "export_rows", lambda dbs, doms: (['{"x":1}'], 0))
    monkeypatch.setattr(af, "pending_new", lambda r, d: 3)
    monkeypatch.setattr(af, "key_unlocked", lambda k: False)
    assert af.run_once(config(tmp_path, repo)) == 2
    st = json.loads((tmp_path / "state" / "status.json").read_text())
    assert st["state"] == "key_locked" and st["waiting_new_samples"] == 3
    assert subprocess.run(["git", "-C", str(repo), "status", "--porcelain"], capture_output=True, text=True).stdout == ""


def test_filed_samples_are_committed_and_pushed(tmp_path, monkeypatch):
    repo = make_repo(tmp_path)
    monkeypatch.setattr(af, "export_rows", lambda dbs, doms: (['{"x":1}'], 0))
    monkeypatch.setattr(af, "pending_new", lambda r, d: 2)
    monkeypatch.setattr(af, "key_unlocked", lambda k: True)

    def fake_main(argv):
        (repo / "catalog" / "summary.json").write_text(json.dumps({"unique": 2, "by_domain": {"strict_c": 2}}))
        (repo / "samples.txt").write_text("new")
        return 0
    monkeypatch.setattr(af.catalog, "main", fake_main)
    assert af.run_once(config(tmp_path, repo)) == 0
    st = json.loads((tmp_path / "state" / "status.json").read_text())
    assert st["state"] == "filed_and_pushed" and st["total"] == 2
    ahead = subprocess.run(["git", "-C", str(repo), "rev-list", "--count", "@{u}..HEAD"], capture_output=True, text=True).stdout.strip()
    assert ahead == "0"


def test_failed_filing_rolls_back_the_working_tree(tmp_path, monkeypatch):
    repo = make_repo(tmp_path)
    monkeypatch.setattr(af, "export_rows", lambda dbs, doms: (['{"x":1}'], 0))
    monkeypatch.setattr(af, "pending_new", lambda r, d: 1)
    monkeypatch.setattr(af, "key_unlocked", lambda k: True)

    def bad_main(argv):
        (repo / "half-signed.txt").write_text("x")
        return 1
    monkeypatch.setattr(af.catalog, "main", bad_main)
    assert af.run_once(config(tmp_path, repo)) == 4
    assert subprocess.run(["git", "-C", str(repo), "status", "--porcelain"], capture_output=True, text=True).stdout == ""


def test_discover_databases_adds_glob_matches_once(tmp_path):
    import cmsamples_autofile as a
    one, two = tmp_path / "a" / "accepted.sqlite3", tmp_path / "b" / "accepted-x.sqlite3"
    for f in (one, two):
        f.parent.mkdir()
        f.write_text("")
    cfg = {"databases": [str(one)], "database_globs": [str(tmp_path / "*" / "accepted*.sqlite3"), str(tmp_path / "none*")]}
    assert a.discover_databases(cfg) == [str(one.resolve()), str(two.resolve())]
    assert a.discover_databases({"databases": [str(tmp_path / "missing.sqlite3")]}) == []
