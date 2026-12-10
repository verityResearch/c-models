import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import think_transform as T  # noqa: E402

CHAIN = "Premises:\n- A(c) → B(c)\n- B(c) → C(c)\n- A(c)\nConclusion: C(c).\nDerivation:\n"


def test_correct_derivation_gets_a_per_step_trace_not_a_copy():
    user = CHAIN + "1. A(c) → B(c) (premise)\n2. B(c) → C(c) (premise)\n3. A(c) (premise)\n4. B(c) (from lines 1, 3)\n5. C(c) (from lines 2, 4)"
    think, answer = T.derivation_trace(user, "Derivation:\n1. ...")
    assert answer == "Verdict: admit."
    assert "Line 4, B(c), cites lines 1, 3: entailed by them" in think and "Line 5" in think
    assert user not in think and "Derivation:" not in think


def test_single_faulty_step_is_named_correctly_whatever_the_stored_response_says():
    user = CHAIN + "1. A(c) → B(c) (premise)\n2. B(c) → C(c) (premise)\n3. A(c) (premise)\n4. B(c) (from lines 1, 3)\n5. C(c) (from lines 3)"
    think, answer = T.derivation_trace(user, "The argument is valid, but the given derivation is faulty: line 1 ...")
    assert answer == "Verdict: request_repair."
    assert "Line 5, C(c), cites line 3: NOT entailed by it" in think and "repaired at line 5" in think


def test_label_that_disagrees_with_the_recheck_is_reported_as_mismatch():
    user = CHAIN + "1. A(c) → B(c) (premise)\n2. B(c) → C(c) (premise)\n3. A(c) (premise)\n4. B(c) (from lines 1, 3)\n5. C(c) (from lines 3)"
    assert T.derivation_trace(user, "Derivation:\n1. x")[0] == "mismatch"


def test_countermodel_rows_evaluate_the_stated_model():
    user = "Premises:\n- A(c) → B(c)\n- A(c)\nConclusion: C(c).\n"
    good = "Counter-model over a 1-element domain: A = {(0,)}; B = {(0,)}; C = {}. Premises hold but conclusion fails."
    think, answer = T.derivation_trace(user, good)
    assert answer == "Verdict: reject." and "false in the model" in think
    bad = "Counter-model over a 1-element domain: A = {(0,)}; B = {}; C = {}. Premises hold but conclusion fails."
    assert T.derivation_trace(user, bad)[0] == "mismatch"


def test_entailment_is_not_domain_closed():
    import derivation_logic as D
    P = D.parse
    assert D.entails([P("P(a)")], P("∀x P(x)")) is False                      # invalid generalisation
    assert D.entails([P("∃x P(x)"), P("∃x Q(x)")], P("∃x (P(x) ∧ Q(x))")) is False   # existential merge
    assert D.entails([P("∀x (A(x) → B(x))"), P("A(c)")], P("B(c)")) is True
    assert D.entails([P("p"), P("p → q")], P("q")) is True                       # zero-arity atoms


def test_dotted_quantifier_scopes_to_the_end():
    import derivation_logic as D
    assert D.parse("∀x. A(x) → B(x)") == ("all", "x", ("imp", ("atom", "A", ("x",)), ("atom", "B", ("x",))))


def test_faulty_generalisation_step_is_flagged():
    user = "Premises:\n- P(a)\nConclusion: ∀x P(x).\nDerivation:\n1. P(a) (premise)\n2. ∀x P(x) (from lines 1)"
    out = T.derivation_trace(user, "The argument is valid, but the given derivation is faulty: line 2 ...")
    assert out[0] == "mismatch"          # the argument is not valid, so it is neither admit nor request_repair


def test_unverifiable_rows_are_dropped_not_trained():
    big = "Premises:\n- R(a, b)\nConclusion: R(b, a).\nDerivation:\n1. R(a, b) (premise)\n2. R(b, a) (from lines )"
    assert T.derivation_trace(big, "Derivation:\n1.")[0] == "mismatch"
    assert T.derivation_trace("Premises:\n- ??? ???\nConclusion: P(a).\n", "Counter-model over a 1-element domain: P = {}. Premises hold but conclusion fails.")[0] == "mismatch"
    assert T.derivation_trace("not a derivation prompt", "x") is None


def test_answer_line_prefixes_bare_labels_only():
    import think_transform as T
    assert T.answer_line("Invalid", "generic") == "Answer: Invalid"
    assert T.answer_line("VALID", "generic") == "Answer: VALID"
    assert T.answer_line("Yes", "generic") == "Answer: Yes"
    assert T.answer_line("Answer: Yes", "generic") == "Answer: Yes"                      # already has the line
    assert T.answer_line("Therefore P evaluates to True.", "generic") == "Therefore P evaluates to True."   # free-text closer untouched
    assert T.answer_line("Invalid", "puzzle") == "Invalid"                                # only the generic format


def test_transform_card_answer_line_is_opt_in():
    import think_transform as T
    card = {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "Is it VALID? Answer Valid or Invalid."},
                         {"role": "assistant", "content": "Invalid. " + "The premises do not force the conclusion because a counterexample exists in which both premises hold and the conclusion fails."}],
            "target_turn_indices": [2], "use": "train"}
    off, e1 = T.transform_card(card, "syllogism-boolean")
    on, e2 = T.transform_card(card, "syllogism-boolean", True)
    assert e1 is None and e2 is None
    assert off["messages"][2]["content"].endswith("</think>\nInvalid")
    assert on["messages"][2]["content"].endswith("</think>\nAnswer: Invalid")


def test_derive_gold_mirrors_the_training_target_for_derivation_shapes():
    ok = CHAIN + "1. A(c) → B(c) (premise)\n2. B(c) → C(c) (premise)\n3. A(c) (premise)\n4. B(c) (from lines 1, 3)\n5. C(c) (from lines 2, 4)"
    assert T.derive_gold(ok, "Derivation:\n1. ...") == ("Verdict", "admit")                       # bare derivation lines -> admit
    bad = CHAIN + "1. A(c) → B(c) (premise)\n2. B(c) → C(c) (premise)\n3. A(c) (premise)\n4. B(c) (from lines 1, 3)\n5. C(c) (from lines 3)"
    assert T.derive_gold(bad, "The argument is valid, but the given derivation is faulty: line 1 ...") == ("Verdict", "request_repair")
    assert T.derive_gold(bad, "Derivation:\n1. x") is None                                       # label disagrees with the re-check: not trained, no gold
    user = "Premises:\n- A(c) → B(c)\n- A(c)\nConclusion: C(c).\n"
    cm = "Counter-model over a 1-element domain: A = {(0,)}; B = {(0,)}; C = {}. Premises hold but conclusion fails."
    assert T.derive_gold(user, cm) == ("Verdict", "reject")                                      # counter-model prose -> reject


def test_derive_gold_trace_puzzle_label_and_free_text():
    assert T.derive_gold("q", "Working: step one gives 3, step two gives 5, so the total is eight.\n\nFinal: 8") == ("Final", "8")
    assert T.derive_gold("q", "Answer: yes\nJustification: the second premise rules out every model in which the conclusion fails.") == ("Answer", "yes")
    assert T.derive_gold("q", "Invalid. The premises do not force the conclusion because a counterexample exists in which both premises hold and the conclusion fails.") == ("Answer", "Invalid")
    assert T.derive_gold("q", "totally unrecognised free text with no label anywhere in it at all") is None
    assert T.parse_answer("Verdict: admit.") == ("Verdict", "admit") and T.parse_answer("Therefore P evaluates to True.") is None
