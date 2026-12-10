import json

import author_tier_rows_v2 as g
import author_tier_tasks as t
import build_tier_acceptance as bta
import file_computed_rows as f


def test_only_verified_unchanged_rows_are_written(tmp_path):
    old = g.VERSION
    g.VERSION = "V2"
    try:
        rows = g.generate(31, 1, 1, 1, tiers=(2, 3), judge_per_cell=1) + t.generate(31, 1, 1, 1, tiers=(2,))
    finally:
        g.VERSION = old
    root = tmp_path / "in"
    g.write(rows, root)
    inv = tmp_path / "inv.json"
    bta.build(root, inv)
    out = tmp_path / "a.dump"
    result = f.build(inv, out)
    assert result["rejected"] == {} and result["written"] > 20
    body = [json.loads(l) for l in out.read_text().splitlines()[1:]]
    assert all(b["acceptance"] == "code_verified" and b["accepted"] for b in body)
    # corrupt one source row: it must be rejected, the rest still written
    path = next(root.glob("T2V2/english-teacher/train.jsonl"))
    lines = path.read_text().splitlines()
    path.write_text("\n".join([lines[0].replace("Final:", "Final: 1")] + lines[1:]) + "\n")
    again = f.build(inv, tmp_path / "b.dump")
    assert again["rejected"] and again["written"] == result["written"] - sum(again["rejected"].values())


def test_strict_c_trace_rows_need_an_ok_sandbox_result():
    import pytest
    from verify_c_trace_rows import row_key
    row = {"id": "r1", "domain": "strict_c", "behavior": "direct", "code": "int f_1(int s){return s;}",
           "target_turn_indices": [2],
           "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "q"},
                        {"role": "assistant", "content": "Working: a\nFinal: 3"}]}
    with pytest.raises(f.Reject):
        f.verify_any(row, None)
    with pytest.raises(f.Reject):
        f.verify_any(row, {row_key(row): "printed '4' but Final is '3'"})
    f.verify_any(row, {row_key(row): "ok"})
    bad = {**row, "messages": row["messages"][:2] + [{"role": "assistant", "content": "Final: 3"}]}
    with pytest.raises(f.Reject):
        f.verify_any(bad, {row_key(bad): "ok"})


def test_strict_c_repair_rows_need_an_ok_repair_result():
    import pytest
    roles = ["system", "user", "assistant", "user", "assistant"]
    row = {"id": "rr1", "domain": "strict_c", "behavior": "repair", "code": "x", "mutant_code": "y",
           "target_turn_indices": [4],
           "messages": [{"role": r, "content": "Working: a\nFinal: 3" if r == "assistant" else "q"} for r in roles]}
    with pytest.raises(f.Reject):
        f.verify_any(row, None)
    with pytest.raises(f.Reject):
        f.verify_any(row, {"rr1": "target is not the original program's run"})
    f.verify_any(row, {"rr1": "ok"})
    bad = dict(row, target_turn_indices=[2])
    with pytest.raises(f.Reject):
        f.verify_any(bad, {"rr1": "ok"})
