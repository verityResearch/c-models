import json

import cmsamples_eval_overlap as o


def _dataset(tmp_path, cands):
    p = tmp_path / "corpus.jsonl"
    p.write_text("".join(json.dumps({"payload": json.dumps({"candidate": c, "provenance": {}})}) + "\n" for c in cands))
    return p


def _eval(tmp_path, cases):
    p = tmp_path / "eval.jsonl"
    p.write_text("".join(json.dumps(c) + "\n" for c in cases))
    return p


def test_judge_shaped_eval_cases_project_and_detect_task_leak(tmp_path):
    ds = _dataset(tmp_path, [{"instruction": "Scenario frame: x. Is it valid?", "response": "Valid."}])
    ev = _eval(tmp_path, [{"id": "a_ok", "task": "Is it valid?", "candidate": "Invalid.", "expected": True, "source": {}},
                          {"id": "b_ok", "task": "Unrelated question?", "candidate": "No.", "expected": False, "source": {}}])
    out = tmp_path / "r.json"
    assert o.main(["--dataset", str(ds), "--eval", str(ev), "--domain", "english", "--out", str(out)]) == 1
    r = json.loads(out.read_text())
    assert r["eval_checked"] == 2 and r["unprojectable"] == []
    assert [x["id"] for x in r["overlaps"]] == ["a_ok"] and r["overlaps"][0]["on"] == ["task"]


def test_strict_c_renamed_code_is_caught_by_structure(tmp_path):
    ds = _dataset(tmp_path, [{"instruction": "Write f.", "code": "int f_12(int x){return x+3;}", "testbench": "t", "evidence": "e"}])
    ev = _eval(tmp_path, [{"id": "c", "task": "Different task", "candidate": "int f_99(int x){return x+7;}", "source": {}}])
    out = tmp_path / "r.json"
    assert o.main(["--dataset", str(ds), "--eval", str(ev), "--domain", "strict_c", "--out", str(out)]) == 1
    assert json.loads(out.read_text())["overlaps"][0]["on"] == ["code_structure"]


def test_disjoint_passes(tmp_path):
    ds = _dataset(tmp_path, [{"instruction": "Q1", "response": "A1"}])
    ev = _eval(tmp_path, [{"id": "z", "task": "Q2", "candidate": "A2", "source": {}}])
    out = tmp_path / "r.json"
    assert o.main(["--dataset", str(ds), "--eval", str(ev), "--domain", "english", "--out", str(out)]) == 0
