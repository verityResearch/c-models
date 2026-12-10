import copy
import json
import random

import pytest

import author_tier_rows_v2 as g
import author_tier_tasks as t
import verify_computed_rows as v


def good_rows():
    old = g.VERSION
    rows = g.generate(21, 2, 2, 1, tiers=(1, 2, 3, 4), judge_per_cell=3) + t.generate(21, 2, 2, 1, tiers=(2, 3, 4, 5, 6))
    g.VERSION = old
    return rows


def test_every_generated_row_verifies():
    rows = good_rows()
    assert len(rows) > 150
    for r in rows:
        assert v.verify_row(r) is True


def mutate_final(r):
    r = copy.deepcopy(r)
    i = r["target_turn_indices"][-1]
    lines = r["messages"][i]["content"].splitlines()
    lines[-1] = "Final: 999999"
    r["messages"][i]["content"] = "\n".join(lines)
    return r


def test_a_wrong_final_answer_is_rejected_for_work_rows():
    n = 0
    for r in good_rows():
        if r["behavior"] in ("direct", "tool_trace", "repair"):
            with pytest.raises(v.Reject):
                v.verify_row(mutate_final(r))
            n += 1
    assert n > 50


def test_a_wrong_judge_verdict_is_rejected():
    flip = {"admit": "reject", "reject": "admit", "request_repair": "admit", "insufficient_evidence": "admit"}
    n = 0
    for r in good_rows():
        if r.get("target") != "judge":
            continue
        r = copy.deepcopy(r)
        review = r["messages"][4]["content"]
        verdict = review.rsplit("Verdict: ", 1)[1].rstrip(".")
        r["messages"][4]["content"] = review.rsplit("Verdict: ", 1)[0] + f"Verdict: {flip[verdict]}."
        with pytest.raises(v.Reject):
            v.verify_row(r)
        n += 1
    assert n > 20


def test_clarification_contract_violations_are_rejected():
    for r in good_rows():
        if r["behavior"] != "clarification":
            continue
        bad = copy.deepcopy(r)
        bad["messages"][2]["content"] = "Final: 3"
        with pytest.raises(Exception):
            v.verify_row(bad)
        break


def test_an_unparseable_prompt_is_rejected_not_guessed():
    r = next(x for x in good_rows() if x["behavior"] == "direct")
    r = copy.deepcopy(r)
    r["messages"][1]["content"] = "Do something unrelated to lists."
    with pytest.raises(v.Reject):
        v.verify_row(r)
