import pytest
import hashlib
import json

import build_teacher_datasets_from_release as b


def test_builds_corpus_verbatim_and_chat_rows(tmp_path):
    rel = tmp_path / "rel"
    rel.mkdir()
    rows = [{"id": "e1", "domain": "english", "training_eligible": True, "acceptance_binding": "x",
             "original_record_sha256": "y", "candidate": {"instruction": "Q?", "response": "A.", "evidence": "A."}},
            {"id": "c1", "domain": "strict_c", "training_eligible": True, "acceptance_binding": "x",
             "original_record_sha256": "y", "candidate": {"instruction": "Write f.", "code": "int f(void){return 0;}",
                                                          "evidence": "Returns zero.", "testbench": "t"}},
            {"id": "e2", "domain": "english", "training_eligible": False,
             "candidate": {"instruction": "Q", "response": "R"}}]
    raws = [json.dumps(r).encode() for r in rows]
    (rel / "samples.jsonl").write_bytes(b"\n".join(raws) + b"\n")
    (rel / "manifest.json").write_text("{}")
    out = tmp_path / "out"
    assert b.main(["--release", str(rel), "--out", str(out)]) == 0
    assert (out / "english" / "corpus.jsonl").read_bytes() == raws[0] + b"\n"   # verbatim, ineligible dropped
    [eng] = [json.loads(l) for l in (out / "english" / "train.jsonl").read_text().splitlines()]
    assert eng["messages"][2]["content"] == "A." and eng["target_turn_indices"] == [2]
    [c] = [json.loads(l) for l in (out / "strict_c" / "train.jsonl").read_text().splitlines()]
    assert "```c\nint f(void){return 0;}\n```" in c["messages"][2]["content"]
    m = json.loads((out / "manifest.json").read_text())
    assert m["domains"]["english"]["rows_detail"][0]["corpus_line_sha256"] == hashlib.sha256(raws[0]).hexdigest()


def test_cmsamples_family_cap_and_signature_gate(tmp_path, monkeypatch):
    import cmsamples_index
    repo = tmp_path / "cm"
    (repo / "catalog").mkdir(parents=True)
    rows = [{"sample_id": f"english/c/{i}", "domain": "english", "training_eligible": True, "family_key": "F",
             "content_key": f"k{i}", "path": f"p{i}", "sample_sha256": "s", "source": "accepted-corpus"} for i in range(7)]
    (repo / "catalog" / "catalog.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    import subprocess
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.email=a@b", "-c", "user.name=a", "commit", "-q",
                    "--allow-empty", "-m", "x"], check=True)
    monkeypatch.setattr(cmsamples_index, "read_payload",
                        lambda repo, row, home=None: b'{"candidate": {"instruction": "Q", "response": "A"}}')
    out = tmp_path / "out"
    assert b.main(["--cmsamples", str(repo), "--out", str(out), "--english-family-cap", "5"]) == 0
    m = json.loads((out / "manifest.json").read_text())
    assert m["domains"]["english"]["rows"] == 5


def test_read_sample_refuses_unsigned(tmp_path):
    import cmsamples_index
    (tmp_path / "x.json.asc").write_text("not signed")
    with pytest.raises(ValueError):
        cmsamples_index.read_sample(tmp_path, {"path": "x.json.asc", "sample_sha256": "0"})
