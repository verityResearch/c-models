"""Tier0 tests for scripts/dedupe_candidates.py (stdlib + pytest only)."""
import json
import os
import subprocess
import sys

import pytest

_SCRIPTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _SCRIPTS)

import dedupe_candidates as dc  # noqa: E402


def quad(i):
    return {"instruction": f"do {i}", "code": f"int f{i}(void){{return {i};}}",
            "testbench": f"assert(f{i}()=={i});"}


def thought_row(code):
    return {"messages": [{"role": "user", "content": "x"},
                         {"role": "assistant",
                          "content": f"<thought>t</thought>\n```c\n{code}\n```"}]}


def _jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_thought_row_code_extracts_fenced_code():
    assert dc.thought_row_code("<thought>a</thought>```c\nint x;\n```") == "int x;\n"


def test_malformed_row_fails_closed():
    with pytest.raises(dc.DedupeError):
        dc.row_keys({"instruction": 1, "code": "x", "testbench": "y"})


def _git(*args, env=None):
    subprocess.run(["git", *args], check=True, env=env)


def test_end_to_end_per_corpus_hits(tmp_path):
    ver = tmp_path / "verified"
    ver.mkdir()
    _jsonl(ver / "q.jsonl", [quad(1), {"quadruplet": quad(9)}])
    _jsonl(ver / "conv.jsonl", [thought_row(quad(2)["code"])])
    prior = tmp_path / "b1"
    prior.mkdir()
    (prior / "judged.json").write_text(json.dumps([quad(3)]))
    work = tmp_path / "w"
    bare = tmp_path / "acc.git"
    _git("init", "-q", str(work))
    (work / "current").mkdir()
    _jsonl(work / "current" / "samples.jsonl", [quad(4)])
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t",
               GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t")
    _git("-C", str(work), "add", ".")
    _git("-C", str(work), "commit", "-qm", "a", env=env)
    _git("clone", "-q", "--bare", str(work), str(bare))

    cands = tmp_path / "c.jsonl"
    _jsonl(cands, [quad(1), quad(2), quad(3), quad(4), quad(5), quad(5)])
    out, rec = tmp_path / "out.jsonl", tmp_path / "r.json"
    rc = dc.main(["--candidates", str(cands), "--out", str(out),
                  "--receipt", str(rec), "--verified-dir", str(ver),
                  "--prior-glob", str(tmp_path / "b*" / "judged.json"),
                  "--accepted-git", str(bare)])
    assert rc == 0
    kept = [json.loads(line) for line in out.read_text().splitlines()]
    assert kept == [quad(5)]
    r = json.loads(rec.read_text())
    assert r["corpora"]["verified"]["dropped"] == 2
    assert r["corpora"]["verified"]["code_hits"] == 2
    assert r["corpora"]["prior_batches"]["key_hits"] == 1
    assert r["corpora"]["accepted"]["dropped"] == 1
    assert r["intra_batch_duplicates"] == 1
    assert r["candidates_out"] == 1


def test_no_corpus_or_missing_sources_fail_closed(tmp_path):
    cands = tmp_path / "c.jsonl"
    _jsonl(cands, [quad(1)])
    base = ["--candidates", str(cands), "--out", str(tmp_path / "o"),
            "--receipt", str(tmp_path / "r")]
    assert dc.main(base) == 2
    assert dc.main(base + ["--prior-glob", str(tmp_path / "nope*")]) == 2
    assert dc.main(base + ["--accepted-git", str(tmp_path / "missing.git")]) == 2
    assert not (tmp_path / "o").exists()
