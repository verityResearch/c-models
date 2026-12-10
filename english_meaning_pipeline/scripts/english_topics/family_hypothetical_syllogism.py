"""Hypothetical Syllogism -- COMPLEXITY-TIERED (0..3) English logic family.

Topic: "Formal Logic: Propositional Logic in Natural Language".

The core form is the hypothetical syllogism (chain rule for implication):

    from (P -> Q) and (Q -> R), conclude (P -> R).

Every conclusion is a PROVABLE TRUTH: each tier embeds a machine-checkable
``_check`` record of kind ``entailment`` so ``logic_oracle.check_record``
re-derives whether the premises semantically entail the candidate conclusion,
independently of the natural-language prose. Implication ``A -> B`` is written
in the oracle's connective set as ``(not A) or B``. The ``thought`` trace is a
substantive derivation that cites propositional logic / named inference rules,
so it passes the deterministic ``verify_thought(require_citation=True)`` gate.

  Level 0 -- the bare two-premise chain (P->Q),(Q->R) and a candidate
             conclusion that ALTERNATES between the valid (P->R) and the
             invalid converse (R->P), so the answer (valid/invalid) varies.
  Level 1 -- a three-premise chain (P->Q),(Q->R),(R->S) entailing (P->S):
             a second inference step (two applications of the chain rule).
  Level 2 -- the same two premises but the conclusion is the CONTRAPOSITIVE of
             the chained implication, (not R)->(not P): hypothetical syllogism
             composed with contraposition (an edge-case re-expression).
  Level 3 -- a four-link chain (P->Q),(Q->R),(R->S),(S->T) where the candidate
             conclusion alternates between the valid full chain (P->T) and a
             fallacious shortcut (the converse T->P), forcing a multi-step
             derivation plus an explicit fallacy discrimination.
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from logic_oracle import entails

_TOPIC = "Formal Logic: Propositional Logic in Natural Language"


def _impl(a, b):
    """Material implication A -> B in the oracle's and/or/not connective set."""
    return f"(not {a}) or {b}"


def _pack(instruction, thought, response, check):
    return {
        "instruction": instruction,
        "thought": thought,
        "response": response,
        "topic": _TOPIC,
        "_check": check,
    }


def family_hypothetical_syllogism(idx, complexity=0):
    complexity = max(0, min(int(complexity), 3))
    if complexity == 0:
        return _level0(idx)
    if complexity == 1:
        return _level1(idx)
    if complexity == 2:
        return _level2(idx)
    return _level3(idx)


def _level0(idx):
    """Two-premise chain; conclusion alternates valid (P->R) vs invalid (R->P)."""
    variables = ["P", "Q", "R"]
    premises = [_impl("P", "Q"), _impl("Q", "R")]
    valid_case = (idx % 2 == 0)
    if valid_case:
        conclusion, disp_concl = _impl("P", "R"), "P → R"
    else:
        conclusion, disp_concl = _impl("R", "P"), "R → P"
    holds = entails(premises, conclusion, variables)
    instruction = (
        "In propositional logic, suppose two conditionals hold: 'If P then Q' "
        "(P → Q) and 'If Q then R' (Q → R). Does it follow that "
        f"'{disp_concl}'? Answer Valid or Invalid."
    )
    if valid_case:
        thought = (
            "This is the hypothetical syllogism (the chain rule of propositional "
            "logic): from P → Q and Q → R one may discharge the shared middle "
            "term Q to obtain P → R. Assuming P, modus ponens on P → Q gives Q, "
            "and modus ponens on Q → R gives R; hence P → R. The inference is "
            "truth-functionally valid: every model of both premises models P → R."
        )
    else:
        thought = (
            "The premises P → Q and Q → R chain (by hypothetical syllogism) only "
            "to P → R, never to its converse R → P. Inferring R → P would be the "
            "fallacy of affirming the consequent: take a model with R true and P "
            "false but Q true — both premises hold yet R → P fails, so in "
            "propositional logic the premises do NOT entail R → P. It is invalid."
        )
    verdict = "Valid" if holds else "Invalid"
    response = (
        f"{verdict} — the premises {'entail' if holds else 'do not entail'} "
        f"{disp_concl}."
    )
    return _pack(instruction, thought, response, {
        "kind": "entailment",
        "premises": premises,
        "conclusion": conclusion,
        "variables": variables,
        "claim": True if valid_case else holds,
    })


def _level1(idx):
    """Three-premise chain (P->Q),(Q->R),(R->S) entailing (P->S)."""
    variables = ["P", "Q", "R", "S"]
    premises = [_impl("P", "Q"), _impl("Q", "R"), _impl("R", "S")]
    conclusion = _impl("P", "S")
    holds = entails(premises, conclusion, variables)
    instruction = (
        "In propositional logic, three conditionals are given: P → Q, Q → R, and "
        "R → S. Determine whether they entail the conditional P → S. "
        "Answer Valid or Invalid."
    )
    thought = (
        "Apply the hypothetical syllogism (chain rule) twice. First combine "
        "P → Q with Q → R to discharge Q and obtain the intermediate P → R. Then "
        "combine that P → R with R → S to discharge R and obtain P → S. "
        "Equivalently, by modus ponens: assuming P yields Q, then R, then S. "
        "Each step is truth-functionally sound, so this two-step propositional "
        "derivation makes P → S a valid consequence of the three premises."
    )
    response = (
        f"Valid — chaining P → Q, Q → R, R → S by hypothetical syllogism "
        f"entails P → S."
    )
    return _pack(instruction, thought, response, {
        "kind": "entailment",
        "premises": premises,
        "conclusion": conclusion,
        "variables": variables,
        "claim": holds,
    })


def _level2(idx):
    """Two premises, but conclusion is the contrapositive (not R)->(not P)."""
    variables = ["P", "Q", "R"]
    premises = [_impl("P", "Q"), _impl("Q", "R")]
    conclusion = _impl("not R", "not P")
    holds = entails(premises, conclusion, variables)
    instruction = (
        "In propositional logic, assume P → Q and Q → R. Decide whether it "
        "follows that ¬R → ¬P (if R is false then P is false). "
        "Answer Valid or Invalid."
    )
    thought = (
        "By hypothetical syllogism the two premises P → Q and Q → R chain to "
        "P → R. An implication is logically equivalent to its contrapositive, so "
        "P → R is equivalent to ¬R → ¬P (propositional logic). Concretely, by "
        "modus tollens: ¬R together with Q → R forces ¬Q, and ¬Q together with "
        "P → Q forces ¬P. Thus ¬R → ¬P is a valid consequence of the premises."
    )
    response = (
        "Valid — the chained implication P → R is equivalent to its "
        "contrapositive ¬R → ¬P, so the premises entail it."
    )
    return _pack(instruction, thought, response, {
        "kind": "entailment",
        "premises": premises,
        "conclusion": conclusion,
        "variables": variables,
        "claim": holds,
    })


def _level3(idx):
    """Four-link chain; conclusion alternates valid (P->T) vs fallacy (T->P)."""
    variables = ["P", "Q", "R", "S", "T"]
    premises = [_impl("P", "Q"), _impl("Q", "R"),
                _impl("R", "S"), _impl("S", "T")]
    valid_case = (idx % 2 == 0)
    if valid_case:
        conclusion, disp_concl = _impl("P", "T"), "P → T"
    else:
        conclusion, disp_concl = _impl("T", "P"), "T → P"
    holds = entails(premises, conclusion, variables)
    instruction = (
        "In propositional logic, a four-link chain of conditionals is asserted: "
        "P → Q, Q → R, R → S, and S → T. Determine whether these premises entail "
        f"'{disp_concl}'. Answer Valid or Invalid."
    )
    if valid_case:
        thought = (
            "Apply the hypothetical syllogism (chain rule) three times along the "
            "links. P → Q with Q → R gives P → R; that with R → S gives P → S; "
            "that with S → T gives P → T. Equivalently, by repeated modus ponens, "
            "assuming P propagates Q, R, S, T in turn. Every step is truth-"
            "functionally sound, so this multi-step propositional derivation "
            "makes P → T a valid consequence of the four premises."
        )
    else:
        thought = (
            "The four conditionals chain by hypothetical syllogism forward to "
            "P → T, but the candidate T → P reverses the chain. Reversing an "
            "implication is the fallacy of affirming the consequent: consider a "
            "model where T is true while P is false (with Q, R, S all true) — "
            "every premise holds yet T → P fails. So in propositional logic the "
            "premises do NOT entail T → P; the chain is one-directional. Invalid."
        )
    verdict = "Valid" if holds else "Invalid"
    response = (
        f"{verdict} — the premises {'entail' if holds else 'do not entail'} "
        f"{disp_concl}."
    )
    return _pack(instruction, thought, response, {
        "kind": "entailment",
        "premises": premises,
        "conclusion": conclusion,
        "variables": variables,
        "claim": True if valid_case else holds,
    })
