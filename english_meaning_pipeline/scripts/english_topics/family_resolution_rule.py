"""Resolution-style propositional entailment family (complexity tiers 0..3).

This family broadens the propositional-logic coverage beyond the existing
modus ponens / syllogism / fallacy set by teaching the resolution pattern over
disjunctive clauses. The conclusion is re-derived by ``logic_oracle.entails`` and
recorded in a machine-checkable ``_check`` payload.

Each tier uses a different proof shape:
  Level 0 -- binary resolution: (P ∨ Q), (¬P ∨ R), (¬Q ∨ R) |= R.
  Level 1 -- near-miss resolution: the same clauses but an over-strong
             conclusion that fails by countermodel.
  Level 2 -- chained resolution with a shared pivot across four literals.
  Level 3 -- a guarded case split: the valid conclusion is only the shared
             consequent, not a specific antecedent branch.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from logic_oracle import entails  # noqa: E402

_TOPIC = "Formal Logic: Resolution and Clause Entailment"


def _pack(instruction, thought, response, check):
    return {
        "instruction": instruction,
        "thought": thought,
        "response": response,
        "topic": _TOPIC,
        "_check": check,
    }


def family_resolution_rule(idx, complexity=0):
    complexity = max(0, min(int(complexity), 3))
    if complexity == 0:
        return _level0(idx)
    if complexity == 1:
        return _level1(idx)
    if complexity == 2:
        return _level2(idx)
    return _level3(idx)


def _label(seed, suffix):
    roots = ["amber", "cedar", "delta", "ember", "frost", "granite",
             "harbor", "indigo", "juniper", "keystone", "lattice",
             "meadow", "nebula", "oracle", "prairie", "quartz",
             "river", "signal", "tidal", "vector", "willow", "zenith"]
    nouns = ["clause", "case", "record", "signal", "token", "frame",
             "ledger", "note", "entry", "packet", "line", "node"]
    return f"{roots[seed % len(roots)]} {nouns[(seed // len(roots)) % len(nouns)]}{suffix}"


def _level0(idx):
    p = _label(idx, "P")
    q = _label(idx + 5, "Q")
    r = _label(idx + 11, "R")
    variables = ["P", "Q", "R"]
    premises = ["P or Q", "(not P) or R", "(not Q) or R"]
    conclusion = "R"
    result = entails(premises, conclusion, variables)
    instruction = (
        f"In clause form, consider: (1) either {p} or {q}; (2) either "
        f"not {p} or {r}; (3) either not {q} or {r}. Does this clause set "
        f"ENTAIL '{r}'? Answer VALID or INVALID."
    )
    thought = (
        "This is resolution over two pivots in propositional logic: from P ∨ Q, "
        "¬P ∨ R, and ¬Q ∨ R, every branch forces R. The proof is a clause-"
        "closure argument in propositional logic: if P holds, the second clause yields R; if Q "
        "holds, the third clause yields R. There is no countermodel with all "
        f"premises true and R false, so entailment is {result}."
    )
    response = (
        f"{'VALID' if result else 'INVALID'} -- the shared consequent R is "
        "forced by resolution across the clauses."
    )
    return _pack(instruction, thought, response,
                 {"kind": "entailment", "premises": premises,
                  "conclusion": conclusion, "variables": variables,
                  "claim": result})


def _level1(idx):
    p = _label(idx, "P")
    q = _label(idx + 7, "Q")
    r = _label(idx + 13, "R")
    variables = ["P", "Q", "R"]
    premises = ["P or Q", "(not P) or R", "(not Q) or R"]
    valid = False
    conclusion = "P"
    result = entails(premises, conclusion, variables)
    instruction = (
        f"In clause form, consider: (1) either {p} or {q}; (2) either not {p} "
        f"or {r}; (3) either not {q} or {r}. Does this clause set ENTAIL the "
        f"specific branch '{p}'? Answer VALID or INVALID."
    )
    thought = (
        "Resolution in propositional logic can derive the common consequent R, but it cannot promote "
        "the clause set to one specific disjunct. A countermodel with P=False, "
        "Q=True, R=True satisfies all premises while making P false, so the "
        "over-strong branch conclusion fails even though the clause set is "
        "consistent with R. That makes the entailment result "
        f"{result}."
    )
    response = (
        f"{'VALID' if result else 'INVALID'} -- the premises do not force the "
        "specific branch P; they only force the shared consequent R."
    )
    return _pack(instruction, thought, response,
                 {"kind": "entailment", "premises": premises,
                  "conclusion": conclusion, "variables": variables,
                  "claim": result})


def _level2(idx):
    p = _label(idx, "P")
    q = _label(idx + 3, "Q")
    r = _label(idx + 9, "R")
    s = _label(idx + 15, "S")
    variables = ["P", "Q", "R", "S"]
    premises = ["P or Q", "(not P) or R", "(not R) or S", "(not Q) or S"]
    conclusion = "S"
    result = entails(premises, conclusion, variables)
    instruction = (
        f"In clause form, consider: (1) either {p} or {q}; (2) either not {p} "
        f"or {r}; (3) either not {r} or {s}; (4) either not {q} or {s}. Does "
        f"this clause set ENTAIL '{s}'? Answer VALID or INVALID."
    )
    thought = (
        "This is a chained resolution proof in propositional logic: P ∨ Q gives two branches, each "
        "branch flows through a different conditional, and both branches end "
        "at S. The proof does not depend on a single lucky valuation; it "
        "works by exhausting the pivot literals and propagating the shared "
        "consequent. Since every satisfying assignment of the premises makes "
        f"S true, the entailment is {result}."
    )
    response = (
        f"{'VALID' if result else 'INVALID'} -- both branches of the clause "
        "chain converge on S."
    )
    return _pack(instruction, thought, response,
                 {"kind": "entailment", "premises": premises,
                  "conclusion": conclusion, "variables": variables,
                  "claim": result})


def _level3(idx):
    p = _label(idx, "P")
    q = _label(idx + 4, "Q")
    r = _label(idx + 8, "R")
    variables = ["P", "Q", "R"]
    premises = ["P or Q", "(not P) or R", "(not Q) or R"]
    conclusion = "P or R"
    result = entails(premises, conclusion, variables)
    instruction = (
        f"In clause form, consider: (1) either {p} or {q}; (2) either not {p} "
        f"or {r}; (3) either not {q} or {r}. Does this clause set ENTAIL the "
        f"weaker conclusion 'either {p} or {r}'? Answer VALID or INVALID."
    )
    thought = (
        "The disjunction P ∨ R is weaker than the resolved conclusion R, so "
        "it is also forced whenever R is forced. This tier checks whether the "
        "reasoner recognizes that a valid entailment survives when the target "
        "is relaxed, but the proof still depends on the clause closure that "
        "makes R unavoidable. There is no countermodel with the premises true "
        f"and P ∨ R false, so the entailment is {result}."
    )
    response = (
        f"{'VALID' if result else 'INVALID'} -- the relaxed conclusion still "
        "follows because R is already forced."
    )
    return _pack(instruction, thought, response,
                 {"kind": "entailment", "premises": premises,
                  "conclusion": conclusion, "variables": variables,
                  "claim": result})
