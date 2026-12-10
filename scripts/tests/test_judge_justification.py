import copy
import pytest

import judge_justification as j

TASK = "Start with the list [3, 1, 2]. Apply these steps in order.\n1. keep only the first occurrence of each value\n2. multiply every value by 5\nReport the final list."
SOLVE = "[independent_solve] Step 1 (first occurrences): [3, 1, 2]\nStep 2 (multiply by 5): [15, 5, 10]\nFinal: [15, 5, 10]"


def card(verdict, cand):
    return {"task": TASK, "independent_solve": SOLVE, "candidate_answer": "Candidate answer to review:\n" + cand, "verdict": verdict, "review": "x"}


GOOD = "Step 1 (first occurrences): [3, 1, 2]\nStep 2 (multiply by 5): [15, 5, 10]\nFinal: [15, 5, 10]"
WRONG = "Step 1 (first occurrences): [3, 1, 2]\nStep 2 (multiply by 5): [8, 6, 7]\nFinal: [8, 6, 7]"
PREFIX = "Step 1 (first occurrences): [3, 1, 2]"


@pytest.mark.parametrize("verdict,cand", [("admit", GOOD), ("reject", WRONG), ("request_repair", PREFIX)])
def test_generated_justifications_verify(verdict, cand):
    c = card(verdict, cand)
    r = j.justify(c)
    j.verify_justification(c, r)
    assert r.endswith(f" Verdict: {verdict}.")


@pytest.mark.parametrize("verdict,cand", [("admit", GOOD), ("reject", WRONG), ("request_repair", PREFIX)])
def test_tampered_justifications_are_rejected(verdict, cand):
    c = card(verdict, cand)
    good = j.justify(c)
    for bad in (good.replace("[15, 5, 10]", "[15, 5, 11]", 1), good.replace("2", "9", 1) if "2" in good else good + "x",
                f"{verdict} - " + good, good[: -len(f" Verdict: {verdict}.")] + " Verdict: admit." if verdict != "admit" else good + " ",
                good.replace(f"Verdict: {verdict}.", f"verdict: {verdict}")):
        if bad == good:
            continue
        with pytest.raises(j.Held):
            j.verify_justification(c, bad)


def test_a_verdict_that_does_not_follow_is_held_not_templated():
    with pytest.raises(j.Held):
        j.justify(card("admit", WRONG))
    with pytest.raises(j.Held):
        j.justify(card("request_repair", GOOD))


def fcard(verdict, solve, cand):
    return {"task": "t", "independent_solve": "[independent_solve] " + solve, "candidate_answer": "Candidate answer to review:\n" + cand,
            "verdict": verdict, "review": "x"}


S = "diff=['a', 'b']; extensions=1; capacity=1; sufficient=False"


@pytest.mark.parametrize("verdict,cand", [
    ("admit", "diff=['a', 'b'], extensions=1, capacity=1, sufficient=False"),
    ("reject", "diff=['a'], extensions=1, capacity=1, sufficient=False"),
    ("reject", "diff=['a', 'b'], extensions claimed as 3, capacity=1, sufficient=False"),
    ("request_repair", "diff=['a', 'b'], extensions=1; the join was never stated"),
])
def test_field_style_justifications_verify_and_tampering_is_held(verdict, cand):
    c = fcard(verdict, S, cand)
    r = j.justify(c)
    j.verify_justification(c, r)
    with pytest.raises(j.Held):
        j.verify_justification(c, r.replace("'a'", "'q'", 1) if "'a'" in r else r + " ")


def test_field_style_row_the_rule_cannot_derive_is_held():
    with pytest.raises(j.Held):   # prose-only failure: nothing stated differs, nothing missing is derivable as reject
        j.justify(fcard("reject", S, "diff=['a', 'b'], extensions=1, capacity=1, sufficient=False; also answered the distractor"))
