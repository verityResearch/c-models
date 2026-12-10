import copy

import verify_prop_text as V

ENT = ("Premises:\n- ¬(Q ∧ S)\n- (Q → R) → ¬¬Q\n- Q\nConclusion: ¬P\n"
       "Does the conclusion follow from the premises in every truth assignment? Answer VALID or INVALID.")
SYS = {"role": "system", "content": "s"}


def repair(draft, fb, fixed, user=ENT):
    return [SYS, {"role": "user", "content": user}, {"role": "assistant", "content": draft},
            {"role": "user", "content": fb}, {"role": "assistant", "content": fixed}]


GOOD = repair("Working:\nEvery assignment that satisfies the premises satisfies the conclusion.\nFinal: VALID",
              "The assignment P=T, Q=T, R=F, S=F makes every premise true and the conclusion false. Recompute.",
              "Working:\nCounterexample: P=T, Q=T, R=F, S=F.\nFinal: INVALID")


def test_text_answers():
    assert V.verify_text(ENT) == "INVALID"
    assert V.verify_text("Formula A: P ∧ Q\nFormula B: Q ∧ P\nq") == "EQUIVALENT"
    assert V.verify_text("Formula A: P → Q\nFormula B: Q → P\nq") == "NOT EQUIVALENT"
    assert V.verify_text("Formula set:\n- P\n- ¬P\nq") == "UNSATISFIABLE"
    assert V.verify_text("Formula set:\n- P ∨ Q\n- ¬P\nq") == "SATISFIABLE"


def test_good_repair_accepted():
    assert V.verify_repair(GOOD)


def test_mutations_rejected():
    for i, new in ((4, GOOD[4]["content"].replace("INVALID", "VALID")),        # wrong correction
                   (2, GOOD[4]["content"]),                                     # draft already right
                   (3, GOOD[3]["content"].replace("P=T", "P=F")),               # evidence no longer a counterexample
                   (3, "Looks wrong. Recompute.")):                             # feedback without evidence
        bad = copy.deepcopy(GOOD)
        bad[i]["content"] = new
        assert not V.verify_repair(bad), (i, new)
    assert not V.verify_repair(GOOD[:3])                                        # shape


def test_equivalence_stated_values_checked():
    user = "Formula A: P → Q\nFormula B: Q → P\nq"
    ok = repair("Working:\nA and B agree on every assignment.\nFinal: EQUIVALENT",
                "At P=T, Q=F A is F and B is T. Recompute.", "Working:\n.\nFinal: NOT EQUIVALENT", user)
    assert V.verify_repair(ok)
    bad = copy.deepcopy(ok); bad[3]["content"] = "At P=T, Q=F A is T and B is F. Recompute."
    assert not V.verify_repair(bad)


def test_bounded_on_deep_iff():
    import time
    t = time.monotonic(); V.verify_text("Formula A: P ↔ Q ↔ R ↔ S ↔ P ↔ Q\nFormula B: (P ↔ Q) ↔ (R ↔ S)\nq")
    assert time.monotonic() - t < 1.0


def test_file_computed_rows_routes_english_logic_rows_to_the_independent_verifiers():
    import pytest
    from file_computed_rows import verify_any
    from verify_computed_rows import Reject
    row = {"domain": "english", "family": "prop_entailment", "behavior": "direct", "target_turn_indices": [2],
           "messages": [{"role": "system", "content": "s"},
                        {"role": "user", "content": "Premises:\n- P\n- P → Q\nConclusion: Q"},
                        {"role": "assistant", "content": "Working: modus ponens.\nFinal: VALID"}]}
    verify_any(row, None)
    row["messages"][2]["content"] = "Working: guess.\nFinal: INVALID"
    with pytest.raises(Reject):
        verify_any(row, None)
