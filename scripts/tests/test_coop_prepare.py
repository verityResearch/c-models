import json

import coop_prepare as C


def row(i, code, ev):
    return {"id": f"x{i}", "code": code, "evidence": ev}


def test_classes_groups_and_residual(tmp_path):
    rows = [row(i, f"unsigned f{i}(unsigned a){{return a+{i};}}", "uses signed overflow and floored modulo") for i in range(6)]
    rows += [row(10 + i, f"int g{i}(int a){{ return a*{i}; }} /* t */", f"unique reasoning number {i} about g{i} multiplications") for i in range(3)]
    rows += [row(20 + i, "int h_%d(int a){ return a + %d; }" % (i, i), "the %s row argues about its own branch %s" % (["first","second","third","fourth","fifth","sixth"][i], ["x","y","z","u","v","w"][i])) for i in range(6)]
    out = tmp_path / "o"
    r = C.prepare(rows, out)
    plan = json.loads((out / "plan.json").read_text())
    assert r["rows"] == 15 and plan["count"] == 15
    assert len(plan["det_rejects"]) == 6 and all("signed" in d["reason"] for d in plan["det_rejects"])   # decided without an LLM
    assert len(plan["groups"]) == 1 and len(plan["groups"][0]["ids"]) == 6      # near-duplicate template h_N
    assert len(plan["residual"]) == 3
    lines = (out / "rows.jsonl").read_text().splitlines()
    assert json.loads(lines[4])["id"] == "r0004"                                # row rNNNN is line NNNN+1
    in_classes = [i for c in plan["classes"] for b in c["buckets"] for i in b]
    assert sorted(plan["residual"] + plan["groups"][0]["ids"] + in_classes + [d["id"] for d in plan["det_rejects"]]) == [f"r{n:04d}" for n in range(15)]
