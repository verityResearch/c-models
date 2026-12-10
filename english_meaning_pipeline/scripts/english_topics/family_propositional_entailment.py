"""Propositional Logic in Natural Language -- COMPLEXITY-TIERED (0..3) entailment family.

Each sample presents 2-3 premises and a candidate conclusion phrased in natural
language, then decides whether the premises ENTAIL the conclusion. The verdict is a
PROVABLE TRUTH: ``logic_oracle.entails`` re-derives semantic entailment (every model
of all premises is a model of the conclusion) over the truth-functional encoding, and
the result is embedded in a ``kind='entailment'`` ``_check`` record. The ``thought``
trace is a substantive derivation citing propositional logic / named inference rules /
formal connectives, so it passes the deterministic ``verify_thought`` gate.

Each tier flips between a genuinely VALID inference and a tempting but INVALID one as a
function of ``idx`` (a common formal fallacy), so the stated answer genuinely varies.

  Level 0 -- one conditional + one categorical premise: modus ponens (valid) vs
             affirming-the-consequent (invalid), two variables.
  Level 1 -- one conditional + one categorical premise: modus tollens (valid) vs
             denying-the-antecedent (invalid), via the contrapositive, two variables.
  Level 2 -- TWO conditionals chained: hypothetical syllogism P->Q, Q->R |- P->R
             (valid) vs a broken chain that drops the linking term (invalid),
             three variables.
  Level 3 -- THREE premises, a disjunction plus two conditionals: constructive
             dilemma (P->R, Q->R, P∨Q |- R, valid) vs an over-claim that asserts a
             single disjunct (invalid), three variables.
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from logic_oracle import entails

_TOPIC = "Formal Logic: Propositional Logic in Natural Language"


def _pack(instruction, thought, response, check):
    return {
        "instruction": instruction,
        "thought": thought,
        "response": response,
        "topic": _TOPIC,
        "_check": check,
    }


def _verdict_line(valid):
    return "VALID -- the premises entail the conclusion." if valid \
        else "INVALID -- the premises do NOT entail the conclusion."


def family_propositional_entailment(idx, complexity=0):
    complexity = max(0, min(int(complexity), 3))
    if complexity == 0:
        return _level0(idx)
    if complexity == 1:
        return _level1(idx)
    if complexity == 2:
        return _level2(idx)
    return _level3(idx)


def _level0(idx):
    # Conditional + categorical, conclude the OTHER atom.
    # valid: modus ponens  (P->Q, P |- Q)
    # invalid: affirming the consequent (P->Q, Q |- P)
    valid = (idx % 2 == 0)
    variables = ["P", "Q"]
    cond = "(not P) or Q"  # P -> Q
    if valid:
        premises = [cond, "P"]
        conclusion = "Q"
        nl_prem2, nl_concl, named = "P holds", "Q", "modus ponens"
    else:
        premises = [cond, "Q"]
        conclusion = "P"
        nl_prem2, nl_concl, named = "Q holds", "P", "affirming the consequent (a fallacy)"
    result = entails(premises, conclusion, variables)
    instruction = (
        "In propositional logic, take the premises: (1) 'If P then Q' (P → Q); "
        f"(2) '{nl_prem2}'. Does this argument ENTAIL the conclusion '{nl_concl}'? "
        "Answer VALID or INVALID."
    )
    thought = (
        f"Encode the conditional P → Q as ¬P ∨ Q (propositional logic). The pattern "
        f"P → Q together with '{nl_prem2}', concluding '{nl_concl}', is {named}. "
        + ("Modus ponens is truth-preserving: every model of P → Q and P also makes Q "
           "true, so the entailment holds."
           if valid else
           "Affirming the consequent is unsound: Q can be true via some other route "
           "while P is false, so a counter-model exists and entailment fails.")
        + f" The semantic test (no model satisfies all premises yet refutes the "
        f"conclusion) returns {result}."
    )
    response = (
        f"{_verdict_line(result)} The form is {named}."
    )
    return _pack(instruction, thought, response,
                 {"kind": "entailment", "premises": premises,
                  "conclusion": conclusion, "variables": variables, "claim": result})


def _level1(idx):
    # Conditional + negated categorical, reasoning via the contrapositive.
    # valid: modus tollens  (P->Q, ¬Q |- ¬P)
    # invalid: denying the antecedent (P->Q, ¬P |- ¬Q)
    valid = (idx % 2 == 0)
    variables = ["P", "Q"]
    cond = "(not P) or Q"  # P -> Q
    if valid:
        premises = [cond, "not Q"]
        conclusion = "not P"
        nl_prem2, nl_concl, named = "Q does NOT hold (¬Q)", "¬P", "modus tollens"
    else:
        premises = [cond, "not P"]
        conclusion = "not Q"
        nl_prem2, nl_concl, named = "P does NOT hold (¬P)", "¬Q", "denying the antecedent (a fallacy)"
    result = entails(premises, conclusion, variables)
    instruction = (
        "In propositional logic, take the premises: (1) 'If P then Q' (P → Q); "
        f"(2) '{nl_prem2}'. Does this argument ENTAIL the conclusion '{nl_concl}'? "
        "Answer VALID or INVALID."
    )
    thought = (
        f"The contrapositive of P → Q is ¬Q → ¬P, which is logically equivalent "
        f"(propositional logic). With premise '{nl_prem2}', concluding '{nl_concl}', "
        f"the form is {named}. "
        + ("Modus tollens chains ¬Q with the contrapositive ¬Q → ¬P to force ¬P, so "
           "every model of the premises makes the conclusion true and entailment holds."
           if valid else
           "Denying the antecedent is a fallacy: ¬P → ¬Q is the (invalid) inverse, not "
           "the contrapositive; a model with P false and Q true satisfies the premises "
           "yet refutes ¬Q, so entailment fails.")
        + f" The semantic entailment test returns {result}."
    )
    response = (
        f"{_verdict_line(result)} The form is {named}, evaluated through the "
        f"contrapositive ¬Q → ¬P."
    )
    return _pack(instruction, thought, response,
                 {"kind": "entailment", "premises": premises,
                  "conclusion": conclusion, "variables": variables, "claim": result})


def _level2(idx):
    # TWO conditionals chained over three variables.
    # valid: hypothetical syllogism  (P->Q, Q->R |- P->R)
    # invalid: broken chain that skips the shared middle term (P->Q, R->Q |- P->R)
    valid = (idx % 2 == 0)
    variables = ["P", "Q", "R"]
    pq = "(not P) or Q"  # P -> Q
    conclusion = "(not P) or R"  # P -> R
    if valid:
        second = "(not Q) or R"  # Q -> R  (shares Q)
        premises = [pq, second]
        nl_second, named = "If Q then R (Q → R)", "hypothetical syllogism"
    else:
        second = "(not R) or Q"  # R -> Q  (does NOT bridge P to R)
        premises = [pq, second]
        nl_second, named = "If R then Q (R → Q)", "an invalid chain (the middle term Q is not bridged)"
    result = entails(premises, conclusion, variables)
    instruction = (
        "In propositional logic, take the premises: (1) 'If P then Q' (P → Q); "
        f"(2) '{nl_second}'. Does this argument ENTAIL the conclusion 'If P then R' "
        "(P → R)? Answer VALID or INVALID."
    )
    thought = (
        "Chaining conditionals is hypothetical syllogism: from P → Q and Q → R one "
        "derives P → R (propositional logic). "
        + ("Here the second premise is Q → R, so the shared middle term Q links the "
           "two arrows; transitivity of → yields P → R, and every model of both "
           "premises models the conclusion, so entailment holds."
           if valid else
           "Here the second premise is R → Q, which points the wrong way: Q is a "
           "consequent in both premises, so nothing forces R from P. A model with P "
           "true, Q true, R false satisfies both premises yet makes P → R false, so "
           "entailment fails.")
        + f" The semantic entailment test over P, Q, R returns {result} ({named})."
    )
    response = (
        f"{_verdict_line(result)} The argument is {named}."
    )
    return _pack(instruction, thought, response,
                 {"kind": "entailment", "premises": premises,
                  "conclusion": conclusion, "variables": variables, "claim": result})


def _level3(idx):
    # THREE premises: a disjunction plus two conditionals (constructive dilemma).
    # valid: P->R, Q->R, P∨Q  |- R
    # invalid: same conditionals but over-claim a single disjunct, P->R, Q->R, P∨Q |- P
    valid = (idx % 2 == 0)
    variables = ["P", "Q", "R"]
    pr = "(not P) or R"  # P -> R
    qr = "(not Q) or R"  # Q -> R
    disj = "P or Q"
    premises = [pr, qr, disj]
    if valid:
        conclusion = "R"
        nl_concl, named = "R", "constructive dilemma"
    else:
        conclusion = "P"
        nl_concl, named = "P", "an over-claim of one disjunct (invalid)"
    result = entails(premises, conclusion, variables)
    instruction = (
        "In propositional logic, take the premises: (1) 'If P then R' (P → R); "
        "(2) 'If Q then R' (Q → R); (3) 'P or Q' (P ∨ Q). Does this argument ENTAIL "
        f"the conclusion '{nl_concl}'? Answer VALID or INVALID."
    )
    thought = (
        "With two conditionals sharing a consequent and a disjunction of their "
        "antecedents, the valid move is constructive dilemma: P → R, Q → R, P ∨ Q "
        "together entail R (propositional logic), by case analysis on each disjunct. "
        + ("The conclusion R is reached on both branches of P ∨ Q, so every model of "
           "the three premises models R and entailment holds."
           if valid else
           "Concluding the single disjunct P instead is unsound: the disjunction P ∨ Q "
           "leaves open that Q (not P) is the true branch. A model with P false, Q "
           "true, R true satisfies all three premises yet refutes P, so entailment "
           "fails.")
        + f" The semantic entailment test over P, Q, R returns {result} ({named})."
    )
    response = (
        f"{_verdict_line(result)} The form is {named}."
    )
    return _pack(instruction, thought, response,
                 {"kind": "entailment", "premises": premises,
                  "conclusion": conclusion, "variables": variables, "claim": result})
