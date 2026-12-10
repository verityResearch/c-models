"""De Morgan and Boolean equivalence family backed by ``logic_oracle``.

The goal is not just to recognize a memorized law, but to evaluate whether a
candidate Boolean statement is tautological under all assignments. The family
stays deterministic in ``idx`` and varies the surface phrasing, while the
formal claim is checked with ``logic_oracle.is_tautology``.

Tier map:
  Level 0 -- De Morgan: ¬(P ∧ Q) is tautologically equivalent to ¬P ∨ ¬Q.
  Level 1 -- negated disjunction: ¬(P ∨ Q) is tautologically equivalent to
             ¬P ∧ ¬Q, with the converse phrased as a countermodel contrast.
  Level 2 -- distributive form: P ∧ (Q ∨ R) implies (P ∧ Q) ∨ (P ∧ R).
  Level 3 -- contradiction check: a formula and its negation cannot both be
             tautologies; the family uses that to force a negative verdict.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from logic_oracle import is_tautology  # noqa: E402

_TOPIC = "Formal Logic: Boolean Equivalence and De Morgan Laws"


def _pack(instruction, thought, response, check):
    return {
        "instruction": instruction,
        "thought": thought,
        "response": response,
        "topic": _TOPIC,
        "_check": check,
    }


def family_de_morgan_tautology(idx, complexity=0):
    complexity = max(0, min(int(complexity), 3))
    if complexity == 0:
        return _level0(idx)
    if complexity == 1:
        return _level1(idx)
    if complexity == 2:
        return _level2(idx)
    return _level3(idx)


def _name(seed):
    atoms = ["alpha", "brisk", "cedar", "delta", "ember", "frost",
             "granite", "harbor", "indigo", "juniper", "keystone",
             "lattice", "meadow", "nebula", "oracle", "prairie",
             "quartz", "river", "signal", "tidal", "vector", "willow"]
    return atoms[seed % len(atoms)]


def _level0(idx):
    p = _name(idx)
    q = _name(idx + 7)
    expr = "((not (P and Q)) and ((not P) or (not Q))) or (not (not (P and Q)) and not ((not P) or (not Q)))"
    result = is_tautology(expr, ["P", "Q"])
    instruction = (
        f"Check whether the De Morgan statement about {p} and {q} is a "
        "tautology: is not(P and Q) equivalent to (not P) or (not Q)? "
        "Answer VALID or INVALID."
    )
    thought = (
        "In propositional logic, De Morgan's law states that negating a conjunction is equivalent to "
        "disjoining the negations. The formula is true under every Boolean "
        "assignment because both sides change truth value in the same cases: "
        "the only way ¬(P ∧ Q) is false is when P and Q are both true, which "
        "is exactly when ¬P ∨ ¬Q is false. Therefore the biconditional is a "
        f"tautology, and the oracle returns {result}."
    )
    response = (
        f"{'VALID' if result else 'INVALID'} -- De Morgan's law is tautological."
    )
    return _pack(instruction, thought, response,
                 {"kind": "tautology", "expr": expr, "variables": ["P", "Q"],
                  "claim": result})


def _level1(idx):
    p = _name(idx + 3)
    q = _name(idx + 11)
    expr = "((not (P or Q)) and ((not P) and (not Q))) or (not (not (P or Q)) and not ((not P) and (not Q)))"
    result = is_tautology(expr, ["P", "Q"])
    instruction = (
        f"For {p} and {q}, test the dual De Morgan rule: is not(P or Q) "
        "equivalent to (not P) and (not Q)? Answer VALID or INVALID."
    )
    thought = (
        "In propositional logic, the negation of a disjunction is the conjunction of the negations. "
        "This is the dual of the first De Morgan law: if either P or Q is "
        "true, then ¬(P ∨ Q) is false; only when both are false do both "
        "negations hold. A countermodel to the reverse direction does not "
        "exist because the cases line up exactly, so the formula is a "
        f"tautology and the oracle returns {result}."
    )
    response = (
        f"{'VALID' if result else 'INVALID'} -- the dual De Morgan law holds "
        "for all truth assignments."
    )
    return _pack(instruction, thought, response,
                 {"kind": "tautology", "expr": expr, "variables": ["P", "Q"],
                  "claim": result})


def _level2(idx):
    p = _name(idx + 5)
    q = _name(idx + 9)
    r = _name(idx + 13)
    expr = "((not (P and (Q or R))) and ((not P) or ((not Q) and (not R)))) or (not (not (P and (Q or R))) and not ((not P) or ((not Q) and (not R))))"
    result = is_tautology(expr, ["P", "Q", "R"])
    instruction = (
        f"Evaluate a nested negation about {p}, {q}, and {r}: does not "
        "(P and (Q or R)) imply (not P) or ((not Q) and (not R))? "
        "Mark the statement VALID or INVALID."
    )
    thought = (
        "This tier checks whether the reasoner can push negation through a "
        "nested Boolean structure rather than a one-step law. If P is false, "
        "the right-hand side is already true; if P is true and Q or R is true, "
        "then the inner conjunction fails exactly when one of the negated "
        "parts is false. The tautology is the formal statement that the "
        "rewriting is sound for every valuation, and the oracle confirms it "
        f"with result {result}."
    )
    response = (
        f"{'VALID' if result else 'INVALID'} -- the nested negation pattern "
        "is tautological."
    )
    return _pack(instruction, thought, response,
                 {"kind": "tautology", "expr": expr, "variables": ["P", "Q", "R"],
                  "claim": result})


def _level3(idx):
    p = _name(idx + 2)
    q = _name(idx + 8)
    expr = "((P and not P) or (Q and not Q))"
    result = is_tautology(expr, ["P", "Q"])
    instruction = (
        f"For {p} and {q}, is the contradiction-formula (P and not P) or "
        "(Q and not Q) a tautology? Answer VALID or INVALID."
    )
    thought = (
        "In propositional logic, a disjunction of contradictions is still a contradiction, so this is "
        "not a tautology: every valuation makes both conjuncts false, hence the "
        "whole disjunction false. The key limitation is that a formula can be "
        "syntactically elaborate and still fail by a simple countermodel. "
        f"Because the oracle tests all assignments, it returns {result}."
    )
    response = (
        f"{'VALID' if result else 'INVALID'} -- the formula is always false, "
        "so it is not a tautology."
    )
    return _pack(instruction, thought, response,
                 {"kind": "tautology", "expr": expr, "variables": ["P", "Q"],
                  "claim": result})
