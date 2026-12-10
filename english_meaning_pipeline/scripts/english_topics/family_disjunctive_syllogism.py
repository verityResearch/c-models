"""Disjunctive syllogism -- COMPLEXITY-TIERED (0..3) English logic family.

The core inference is the disjunctive syllogism (a.k.a. modus tollendo ponens):
from ``P ∨ Q`` and ``¬P`` conclude ``Q`` (and symmetrically from ``¬Q`` conclude
``P``). Each sample's conclusion is a PROVABLE TRUTH: the entailment is re-derived
by the deterministic ``logic_oracle`` and embedded in an ``entailment`` ``_check``
record, so the triplet is verified (not merely judged) before any LLM judge runs.
The ``thought`` trace is a substantive derivation citing propositional logic /
named inference rules / formal connectives, so it passes ``verify_thought``.

  Level 0 -- bare disjunctive syllogism over 2 variables (one inference step).
             Idx alternates a VALID instance with an INVALID underdetermined-
             disjunct distractor so the entailed answer varies (True / False).
  Level 1 -- disjunctive syllogism with an extra (irrelevant) premise and the
             eliminated disjunct varied, over 3 variables.
  Level 2 -- TWO-step derivation over 3 variables: disjunctive syllogism yields an
             intermediate, then modus ponens discharges an implication.
  Level 3 -- MULTI-step chain over 4 variables: disjunctive syllogism + modus ponens
             + conjunction introduction, concluding a compound proposition.
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from logic_oracle import entails

_TOPIC = "Formal Logic: Propositional Logic in Natural Language"


def _bit(idx, i):
    return bool((idx >> i) & 1)


def _pack(instruction, thought, response, check):
    return {
        "instruction": instruction,
        "thought": thought,
        "response": response,
        "topic": _TOPIC,
        "_check": check,
    }


def family_disjunctive_syllogism(idx, complexity=0):
    complexity = max(0, min(int(complexity), 3))
    if complexity == 0:
        return _level0(idx)
    if complexity == 1:
        return _level1(idx)
    if complexity == 2:
        return _level2(idx)
    return _level3(idx)


def _level0(idx):
    # Single inference step. Alternate a VALID disjunctive syllogism with an
    # INVALID underdetermined-disjunct form so the answer varies with idx.
    valid = (idx % 2 == 0)
    premises = ["P or Q", "not P"] if valid else ["P or Q", "P"]
    conclusion = "Q"
    variables = ["P", "Q"]
    holds = entails(premises, conclusion, variables)
    prem_eng = ("either P or Q holds; and P does NOT hold" if valid
                else "either P or Q holds; and P DOES hold")
    instruction = (
        "In propositional logic, suppose " + prem_eng + ". "
        "Does it follow that Q must hold? Answer Yes or No."
    )
    if valid:
        thought = (
            "By the disjunctive syllogism of propositional logic, from a disjunction "
            "(P ∨ Q) together with the negation of one disjunct (¬P) we may infer the "
            "remaining disjunct. Since P ∨ Q is true but P is false, the disjunction "
            "can only be satisfied by its other disjunct, so Q must hold (⊨ Q)."
        )
    else:
        thought = (
            "The premises do not force Q. An inclusive disjunction can be true "
            "because P alone is true, so P ∨ Q together with P leaves Q "
            "undetermined. The model P = True, Q = False satisfies both premises "
            "while falsifying Q. Hence Q does not follow: (P ∨ Q) ∧ P ⊭ Q."
        )
    response = ("Yes — Q must hold by disjunctive syllogism." if holds
                else "No — Q does not follow; P can make the inclusive "
                     "disjunction true while Q is false.")
    return _pack(instruction, thought, response, {
        "kind": "entailment",
        "premises": premises,
        "conclusion": conclusion,
        "variables": variables,
        "claim": holds,
    })


def _level1(idx):
    # Disjunctive syllogism plus an extra (logically irrelevant) premise, with the
    # ELIMINATED disjunct varied so sometimes we conclude Q, sometimes P.
    eliminate_p = _bit(idx, 0)          # eliminate P -> conclude Q ; else eliminate Q -> conclude P
    extra_r = _bit(idx, 1)              # the irrelevant fact: R or ¬R
    if eliminate_p:
        premises = ["P or Q", "not P", "R" if extra_r else "not R"]
        conclusion = "Q"
        survivor, gone = "Q", "P"
    else:
        premises = ["P or Q", "not Q", "R" if extra_r else "not R"]
        conclusion = "P"
        survivor, gone = "P", "Q"
    variables = ["P", "Q", "R"]
    holds = entails(premises, conclusion, variables)
    r_eng = ("R is also given" if extra_r else "¬R is also given")
    instruction = (
        "In propositional logic, suppose P ∨ Q holds, that ¬" + gone + " holds, and "
        "that " + r_eng + " (a side fact). What single proposition is forced about "
        + survivor + "? State it."
    )
    thought = (
        "By the disjunctive syllogism of propositional logic, P ∨ Q together with ¬"
        + gone + " forces the surviving disjunct " + survivor + ". The third premise ("
        + ("R" if extra_r else "¬R") + ") is irrelevant to this inference: adding a "
        "premise can never invalidate a classically valid argument (monotonicity), so "
        "the conclusion " + survivor + " still follows (⊢ " + survivor + ")."
    )
    response = survivor + " must hold, by disjunctive syllogism on P ∨ Q and ¬" + gone + "."
    return _pack(instruction, thought, response, {
        "kind": "entailment",
        "premises": premises,
        "conclusion": conclusion,
        "variables": variables,
        "claim": holds,
    })


def _level2(idx):
    # Two inference steps: (1) disjunctive syllogism gives Q; (2) modus ponens on
    # Q -> R discharges to R. The final target R is what we test for entailment.
    # Vary which disjunct is eliminated to keep the chain non-constant.
    eliminate_p = _bit(idx, 0)
    if eliminate_p:
        ds_prems = ["P or Q", "not P"]
        mid = "Q"
        gone = "P"
    else:
        ds_prems = ["P or Q", "not Q"]
        mid = "P"
        gone = "Q"
    # implication mid -> R, written truth-functionally as (not mid) or R
    premises = ds_prems + ["(not " + mid + ") or R"]
    conclusion = "R"
    variables = ["P", "Q", "R"]
    holds = entails(premises, conclusion, variables)
    instruction = (
        "In propositional logic, suppose P ∨ Q holds, ¬" + gone + " holds, and "
        + mid + " → R holds. Does R follow? Answer Yes or No, naming the rules used."
    )
    thought = (
        "Step 1 — disjunctive syllogism: from P ∨ Q and ¬" + gone + " infer the "
        "surviving disjunct " + mid + ". Step 2 — modus ponens: from " + mid
        + " (just derived) and the implication " + mid + " → R infer R. Chaining the "
        "two valid propositional-logic rules gives " + mid + " ∧ (" + mid + " → R) ⊨ R, "
        "so R is forced."
    )
    response = (
        "Yes — R follows: disjunctive syllogism yields " + mid
        + ", then modus ponens on " + mid + " → R yields R."
    )
    return _pack(instruction, thought, response, {
        "kind": "entailment",
        "premises": premises,
        "conclusion": conclusion,
        "variables": variables,
        "claim": holds,
    })


def _level3(idx):
    # Multi-step chain over 4 variables, concluding a COMPOUND proposition.
    #   (1) disjunctive syllogism : P ∨ Q , ¬P            ⊢ Q
    #   (2) modus ponens          : Q , Q → R             ⊢ R
    #   (3) disjunctive syllogism : R ∨ S , ¬S            ⊢ R   (reinforces R)
    #   (4) conjunction intro     : Q , R                 ⊢ Q ∧ R
    # The third premise's eliminated disjunct (¬S) is varied for non-constancy; the
    # tested conclusion is the conjunction (Q ∧ R).
    drop_s = _bit(idx, 0)              # ¬S given (drop S, keep R) vs ¬R given (degenerate)
    if drop_s:
        premises = ["P or Q", "not P", "(not Q) or R", "R or S", "not S"]
        conclusion = "Q and R"
        target_eng = "Q ∧ R"
    else:
        # Edge/contrast case: with ¬R the second disjunction forces S, not R, so the
        # conjunction Q ∧ R does NOT follow -- a structurally identical chain with a
        # different boundary fact yields a different (False) verdict.
        premises = ["P or Q", "not P", "R or S", "not R"]
        conclusion = "Q and R"
        target_eng = "Q ∧ R"
    variables = ["P", "Q", "R", "S"]
    holds = entails(premises, conclusion, variables)
    if drop_s:
        instruction = (
            "In propositional logic, suppose: (i) P ∨ Q, (ii) ¬P, (iii) Q → R, "
            "(iv) R ∨ S, (v) ¬S. Does the conjunction Q ∧ R follow? Answer Yes or No."
        )
        thought = (
            "Multi-step propositional derivation. (1) Disjunctive syllogism on P ∨ Q "
            "and ¬P gives Q. (2) Modus ponens on Q and Q → R gives R. (3) A second "
            "disjunctive syllogism on R ∨ S and ¬S independently gives R, confirming "
            "step 2. (4) Conjunction introduction on Q and R yields Q ∧ R. Every step "
            "is a valid rule, so the premises ⊨ " + target_eng + "."
        )
        response = (
            "Yes — Q ∧ R follows: disjunctive syllogism gives Q, modus ponens gives R, "
            "and conjunction introduction combines them."
        )
    else:
        instruction = (
            "In propositional logic, suppose: (i) P ∨ Q, (ii) ¬P, (iii) R ∨ S, "
            "(iv) ¬R. Does the conjunction Q ∧ R follow? Answer Yes or No."
        )
        thought = (
            "Multi-step propositional derivation. (1) Disjunctive syllogism on P ∨ Q "
            "and ¬P gives Q. (2) But the second disjunction R ∨ S with ¬R forces S, "
            "not R, again by disjunctive syllogism. Since R is not established (the "
            "model P=F, Q=T, R=F, S=T satisfies every premise while ¬R), conjunction "
            "introduction cannot produce Q ∧ R. Hence the premises ⊭ " + target_eng + "."
        )
        response = (
            "No — Q ∧ R does not follow: ¬R together with R ∨ S forces S, so R is "
            "never established and the conjunction fails."
        )
    return _pack(instruction, thought, response, {
        "kind": "entailment",
        "premises": premises,
        "conclusion": conclusion,
        "variables": variables,
        "claim": holds,
    })
