import json
import re

import pytest

import author_tier_rows_v2 as g
from build_tier_acceptance import project_row


def rows():
    return g.generate(7, 3, 3, 2)


def test_every_row_projects_and_targets_assistant_turns():
    for r in rows():
        items = project_row(r, "f", 1)
        assert items and all(i["candidate"]["response"].strip() for i in items)
        assert all(r["messages"][t]["role"] == "assistant" for t in r["target_turn_indices"])


def test_final_answers_match_an_independent_recomputation():
    import random
    rng = random.Random(3)
    for k in (2, 3, 4, 5, 6):
        xs, steps = g.build_chain(rng, k)
        cur = xs
        for s in steps:
            cur = g.OPS[s["op"]]["apply"](cur, **s["args"])
        for q, (fn, _) in g.QUERIES.items():
            text, shown = g.work_text("english", steps, q, xs=xs)
            assert text.splitlines()[-1] == f"Final: {fn(cur)}" and shown[-1]["out"] == cur


def test_repair_rows_train_only_on_the_corrected_turn_and_the_first_attempt_is_wrong():
    reps = [r for r in rows() if r["behavior"] == "repair"]
    assert reps
    for r in reps:
        assert r["target_turn_indices"] == [4]
        assert r["messages"][2]["content"] != r["messages"][4]["content"]
        assert "is wrong" in r["messages"][3]["content"]


def test_json_clarifications_have_exactly_the_requested_keys_and_plain_ones_show_verified_steps():
    cl = [r for r in rows() if r["behavior"] == "clarification"]
    js = [r for r in cl if r["messages"][2]["content"].startswith("{")]
    assert js and len(js) < len(cl)
    for r in js:
        assert set(json.loads(r["messages"][2]["content"])) == {"missing", "next_action"}
        assert "next_action" in r["messages"][1]["content"] or "JSON" in r["messages"][1]["content"]
        assert "(not stated)" in r["messages"][1]["content"]
    plain = [r for r in cl if r not in js]
    assert plain and all("cannot finish" in r["messages"][2]["content"] for r in plain)


def test_rows_are_unique_and_tiered():
    rs = rows()
    assert len({r["id"] for r in rs}) == len(rs)
    assert {r["corpus_version"] for r in rs} == {f"T{n}V1" for n in (1, 2, 3, 4, 5, 6)}


def test_written_lines_hash_to_the_row_sha_the_selector_rechecks(tmp_path):
    import hashlib
    g.write(g.generate(5, 1, 1, 1), tmp_path)
    files = sorted(tmp_path.glob("T*V1/*/train.jsonl"))
    assert files
    for f in files:
        for number, raw in enumerate(f.read_bytes().splitlines(), 1):
            [item] = project_row(json.loads(raw), str(f), number)[:1]
            assert item["origins"][0]["row_sha256"] == hashlib.sha256(raw).hexdigest()


def test_judge_rows_project_with_the_verdict_the_code_decided():
    import random
    rng = random.Random(5)
    seen = {}
    for domain in ("english", "strict_c"):
        for tier in (2, 3, 4, 5, 6):
            for verdict in g.VERDICTS:
                for _ in range(6):
                    r = g.author_judge(rng, domain, tier, verdict, "t")
                    if r is None:
                        continue
                    (cand,) = project_row(r, "f", 1)
                    assert cand["domain"] == "judge" and cand["candidate"]["verdict"] == verdict
                    seen[verdict] = seen.get(verdict, 0) + 1
    assert set(seen) == set(g.VERDICTS)


def test_judge_reject_names_a_step_that_really_differs_and_admit_matches_the_solve():
    import random
    rng = random.Random(9)
    for _ in range(20):
        r = g.author_judge(rng, "english", 4, "admit", "t")
        c = project_row(r, "f", 1)[0]["candidate"]
        assert c["independent_solve"].split("] ", 1)[1] == c["candidate_answer"].split("\n", 1)[1]
        r = None
        while r is None:
            r = g.author_judge(rng, "english", 4, "reject", "t")
        c = project_row(r, "f", 1)[0]["candidate"]
        assert c["independent_solve"].split("] ", 1)[1] != c["candidate_answer"].split("\n", 1)[1]


def test_write_puts_both_domains_judge_rows_in_one_judge_file(tmp_path):
    rs = g.generate(3, 1, 1, 1, tiers=(3,), judge_per_cell=2)
    g.write(rs, tmp_path)
    judge = (tmp_path / "T3V1" / "judge" / "train.jsonl").read_text().splitlines()
    assert len(judge) == sum(1 for r in rs if r.get("target") == "judge") and judge
    assert (tmp_path / "T3V1" / "english-teacher" / "train.jsonl").exists()


def test_version_stamp_and_depth_one_work_rows(tmp_path):
    old = g.VERSION
    try:
        g.VERSION = "V2"
        rs = g.generate(4, 2, 1, 1, tiers=(1,))
        assert {r["corpus_version"] for r in rs} == {"T1V2"}
        assert {"direct", "repair", "tool_trace", "clarification"} <= {r["behavior"] for r in rs}
        g.write(rs, tmp_path)
        assert sorted(p.name for p in tmp_path.glob("T*V*")) == ["T1V2"]
    finally:
        g.VERSION = old
