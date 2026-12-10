"""Modus Tollens -- COMPLEXITY-TIERED (0..3) English propositional-logic family.

Modus tollens: from (P -> Q) and ¬Q, conclude ¬P. The conclusion is a PROVABLE
TRUTH: every tier embeds a machine-checkable ``_check`` of kind ``entailment`` that
``logic_oracle`` re-derives (implication ``P -> Q`` is written ``(not P) or Q``),
so the triplet is verified -- not merely judged -- before any LLM judge runs. Each
``thought`` cites modus tollens / the contrapositive / propositional logic so it
passes the deterministic ``verify_thought(require_citation=True)`` gate.

  Level 0 -- the bare rule: (P -> Q), ¬Q  ⊢  ¬P, with idx selecting the VALID
             modus-tollens form vs the INVALID "affirming the consequent" fallacy.
  Level 1 -- a two-link backward chain: (P -> Q), (Q -> R), ¬R  ⊢  ¬P.
  Level 2 -- a contrast tier: modus tollens vs the INVALID "denying the antecedent"
             fallacy, idx choosing which schema is presented and judged.
  Level 3 -- a three-link backward chain: (P -> Q), (Q -> R), (R -> S), ¬S  ⊢  ¬P.
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from logic_oracle import entails

_TOPIC = "Formal Logic: Propositional Logic in Natural Language"


def _impl(a, b):
    """Truth-functional implication A -> B as (not A) or B."""
    return f"(not {a}) or {b}"


def _pack(instruction, thought, response, check):
    return {
        "instruction": instruction,
        "thought": thought,
        "response": response,
        "topic": _TOPIC,
        "_check": check,
    }


def family_modus_tollens(idx, complexity=0):
    complexity = max(0, min(int(complexity), 3))
    if complexity == 0:
        return _level0(idx)
    if complexity == 1:
        return _level1(idx)
    if complexity == 2:
        return _level2(idx)
    return _level3(idx)


def _level0(idx):
    """Bare modus tollens vs affirming-the-consequent, selected by idx parity."""
    valid = (idx % 2 == 0)
    if valid:
        premises = [_impl("P", "Q"), "not Q"]
        conclusion = "not P"
        nl_premises = ("If it is raining (P) then the ground is wet (Q); "
                       "and the ground is NOT wet (¬Q).")
        ask = "Does it validly follow that it is NOT raining (¬P)?"
        rule_name = "modus tollens"
    else:
        # Affirming the consequent: (P -> Q), Q  ⊢?  P  -- INVALID.
        premises = [_impl("P", "Q"), "Q"]
        conclusion = "P"
        nl_premises = ("If it is raining (P) then the ground is wet (Q); "
                       "and the ground IS wet (Q).")
        ask = "Does it validly follow that it is raining (P)?"
        rule_name = "affirming the consequent"
    value = entails(premises, conclusion, ["P", "Q"])
    instruction = (
        f"In propositional logic: {nl_premises} {ask} "
        f"Answer Yes (valid) or No (invalid)."
    )
    if valid:
        thought = (
            "This is modus tollens (propositional logic): from the implication "
            "P → Q and the negation of its consequent ¬Q, the contrapositive "
            "¬Q → ¬P fires, so ¬P follows. Every model of (¬P ∨ Q) ∧ ¬Q also "
            f"satisfies ¬P, hence the entailment holds and the answer is "
            f"{'Yes' if value else 'No'}."
        )
    else:
        thought = (
            "This pattern is affirming the consequent, NOT modus tollens "
            "(propositional logic): from P → Q and Q one cannot infer P, because "
            "Q may hold for other reasons. The assignment P = False, Q = True "
            "satisfies both premises yet falsifies P, so the entailment fails and "
            f"the answer is {'Yes' if value else 'No'}."
        )
    response = (
        f"{'Yes' if value else 'No'} — the inference is "
        f"{'valid by ' + rule_name if value else 'invalid (' + rule_name + ')'}."
    )
    return _pack(instruction, thought, response,
                 {"kind": "entailment", "premises": premises,
                  "conclusion": conclusion, "variables": ["P", "Q"],
                  "claim": value})


def _level1(idx):
    """Two-link backward chain: (P -> Q), (Q -> R), ¬R  ⊢  ¬P."""
    premises = [_impl("P", "Q"), _impl("Q", "R"), "not R"]
    conclusion = "not P"
    variables = ["P", "Q", "R"]
    value = entails(premises, conclusion, variables)
    instruction = (
        "In propositional logic, suppose P → Q, Q → R, and ¬R all hold. "
        "Apply modus tollens to determine whether ¬P necessarily follows. "
        "Answer Yes or No."
    )
    thought = (
        "Chain two applications of modus tollens (propositional logic). From "
        "Q → R and ¬R, the contrapositive ¬R → ¬Q gives ¬Q. Then from P → Q "
        "and the freshly derived ¬Q, a second modus tollens (¬Q → ¬P via the "
        "contrapositive) yields ¬P. Semantically, every model of "
        "(¬P ∨ Q) ∧ (¬Q ∨ R) ∧ ¬R also satisfies ¬P, so the answer is "
        f"{'Yes' if value else 'No'}."
    )
    response = (
        f"{'Yes' if value else 'No'} — two chained modus-tollens steps derive ¬P "
        f"from P → Q, Q → R, and ¬R."
    )
    return _pack(instruction, thought, response,
                 {"kind": "entailment", "premises": premises,
                  "conclusion": conclusion, "variables": variables,
                  "claim": value})


def _level2(idx):
    """Contrast tier: modus tollens vs denying-the-antecedent, selected by idx."""
    good = (idx % 2 == 0)
    if good:
        # Modus tollens: (P -> Q), ¬Q  ⊢  ¬P  -- VALID.
        premises = [_impl("P", "Q"), "not Q"]
        conclusion = "not P"
        schema = "P → Q, ¬Q ⊢ ¬P"
        label = "modus tollens"
    else:
        # Denying the antecedent: (P -> Q), ¬P  ⊢?  ¬Q  -- INVALID.
        premises = [_impl("P", "Q"), "not P"]
        conclusion = "not Q"
        schema = "P → Q, ¬P ⊢ ¬Q"
        label = "denying the antecedent"
    variables = ["P", "Q"]
    value = entails(premises, conclusion, variables)
    instruction = (
        f"In propositional logic, classify the argument schema {schema}. "
        f"Is it a VALID entailment? Answer Yes or No."
    )
    if good:
        thought = (
            "Compare two superficially similar schemas (propositional logic). "
            "P → Q, ¬Q ⊢ ¬P is modus tollens: the contrapositive ¬Q → ¬P is "
            "logically equivalent to P → Q, so denying the consequent forces "
            "denying the antecedent. No model of (¬P ∨ Q) ∧ ¬Q falsifies ¬P, "
            f"hence the schema is valid and the answer is {'Yes' if value else 'No'}."
        )
    else:
        thought = (
            "Compare two superficially similar schemas (propositional logic). "
            "P → Q, ¬P ⊢ ¬Q is denying the antecedent, the invalid cousin of "
            "modus tollens: from a false antecedent nothing follows about Q. The "
            "model P = False, Q = True satisfies (¬P ∨ Q) ∧ ¬P yet falsifies ¬Q, "
            f"so the schema is invalid and the answer is {'Yes' if value else 'No'}."
        )
    response = (
        f"{'Yes' if value else 'No'} — {schema} is "
        f"{'valid (' + label + ')' if value else 'invalid (' + label + ')'}."
    )
    return _pack(instruction, thought, response,
                 {"kind": "entailment", "premises": premises,
                  "conclusion": conclusion, "variables": variables,
                  "claim": value})


def _level3(idx):
    """Three-link backward chain: (P -> Q), (Q -> R), (R -> S), ¬S  ⊢  ¬P."""
    premises = [_impl("P", "Q"), _impl("Q", "R"), _impl("R", "S"), "not S"]
    conclusion = "not P"
    variables = ["P", "Q", "R", "S"]
    value = entails(premises, conclusion, variables)
    instruction = (
        "In propositional logic, suppose the chain P → Q, Q → R, R → S holds "
        "together with ¬S. Using repeated modus tollens, determine whether ¬P "
        "necessarily follows. Answer Yes or No."
    )
    thought = (
        "Propagate the negation backward along the implication chain with three "
        "modus-tollens steps (propositional logic). From R → S and ¬S, the "
        "contrapositive gives ¬R. From Q → R and ¬R, a second step gives ¬Q. "
        "From P → Q and ¬Q, a third step gives ¬P. Equivalently the hypothetical "
        "syllogism collapses the chain to P → S, whose contrapositive ¬S → ¬P "
        "fires on ¬S. Every model of all four premises satisfies ¬P, so the "
        f"answer is {'Yes' if value else 'No'}."
    )
    response = (
        f"{'Yes' if value else 'No'} — three chained modus-tollens steps carry ¬S "
        f"back through R, Q, and P to conclude ¬P."
    )
    return _pack(instruction, thought, response,
                 {"kind": "entailment", "premises": premises,
                  "conclusion": conclusion, "variables": variables,
                  "claim": value})
