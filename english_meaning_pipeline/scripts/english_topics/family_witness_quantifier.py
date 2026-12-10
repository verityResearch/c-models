"""Witness-focused nested-quantifier family backed by ``logic_oracle``.

This family complements the existing alternation-order module by focusing on
the proof shape: when does a single witness work, and when does the witness
have to depend on the outer variable? The claims are checked by
``logic_oracle.nested_quantifier_eval``.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from logic_oracle import nested_quantifier_eval  # noqa: E402

_TOPIC = "Formal Logic: Witnesses and Quantifier Scope"


def _pack(instruction, thought, response, check):
    return {
        "instruction": instruction,
        "thought": thought,
        "response": response,
        "topic": _TOPIC,
        "_check": check,
    }


def family_witness_quantifier(idx, complexity=0):
    complexity = max(0, min(int(complexity), 3))
    if complexity == 0:
        return _level0(idx)
    if complexity == 1:
        return _level1(idx)
    if complexity == 2:
        return _level2(idx)
    return _level3(idx)


def _surface(seed):
    words = ["amber", "brisk", "cedar", "delta", "ember", "frost",
             "granite", "harbor", "indigo", "juniper", "keystone",
             "lattice", "meadow", "nebula", "oracle", "prairie",
             "quartz", "river", "signal", "tidal", "vector", "willow"]
    return words[seed % len(words)]


def _level0(idx):
    body = "(x and y) or ((not x) and (not y))"
    result = nested_quantifier_eval("forall", "x", "exists", "y", body)
    instruction = (
        "Let x and y range over the Boolean values false and true. Does every "
        "x have a matching y with the same truth value (both true or both "
        "false)? Decide VALID or INVALID."
    )
    thought = (
        "This is the direct witness pattern in first-order logic / nested quantifier logic: for each x, choose y = x. The "
        "body is the biconditional x ↔ y written in Boolean form, so the "
        "outer universal is satisfied by a witness that depends on x. The "
        "claim is true, and the oracle verifies it by finite enumeration."
    )
    response = (
        f"{'VALID' if result else 'INVALID'} -- y can be chosen as a function "
        "of x, so the witness exists for every x."
    )
    return _pack(instruction, thought, response,
                 {"kind": "nested_quantifier", "outer_q": "forall",
                  "outer_var": "x", "inner_q": "exists", "inner_var": "y",
                  "body": body, "claim": result})


def _level1(idx):
    a = _surface(idx + 4)
    b = _surface(idx + 10)
    body = "(not x) or y"
    result = nested_quantifier_eval("exists", "y", "forall", "x", body)
    instruction = (
        f"For {a} and {b}, is there a single y that makes x implies y true "
        "for every x? Decide VALID or INVALID."
    )
    thought = (
        "In first-order logic / nested quantifier logic, a single witness works here: choose y = True. Then x → y is true "
        "for both x=False and x=True. This level contrasts with the more "
        "common mistake of assuming a witness must vary; here the same y "
        "covers every outer assignment, so the existential-universal claim "
        f"returns {result}."
    )
    response = (
        f"{'VALID' if result else 'INVALID'} -- one witness, y=True, works for "
        "every x."
    )
    return _pack(instruction, thought, response,
                 {"kind": "nested_quantifier", "outer_q": "exists",
                  "outer_var": "y", "inner_q": "forall", "inner_var": "x",
                  "body": body, "claim": result})


def _level2(idx):
    a = _surface(idx + 8)
    b = _surface(idx + 14)
    body = "((x and z) or ((not x) and z))"
    result = nested_quantifier_eval(
        "forall", "x", "exists", "y", body, other_vars=["z"]
    )
    instruction = (
        f"Consider this quantifier claim (about {a}): for all x, there exists a "
        "y such that the body holds, where the body is true exactly when z is "
        "true (it does not depend on x or y at all). If z is then universally "
        "closed -- the claim must hold for every value of z -- is the overall "
        "statement VALID or INVALID?"
    )
    thought = (
        "In first-order logic / nested quantifier logic, the free variable z is decisive: if z is false, the body collapses "
        "to false no matter what y does; if z is true, any y works. Because "
        "the function closes universally over free variables, the claim is "
        "only true when every z-assignment succeeds. That makes the proof "
        "shape explicit: a witness can exist locally yet still fail globally "
        f"after closure. The oracle's result is {result}."
    )
    response = (
        f"{'VALID' if result else 'INVALID'} -- the universally closed free "
        "parameter controls whether any witness exists."
    )
    return _pack(instruction, thought, response,
                 {"kind": "nested_quantifier", "outer_q": "forall",
                  "outer_var": "x", "inner_q": "exists", "inner_var": "y",
                  "body": body, "other_vars": ["z"], "claim": result})


def _level3(idx):
    a = _surface(idx + 2)
    b = _surface(idx + 12)
    body = "(x and (not x))"
    result = nested_quantifier_eval("forall", "x", "exists", "y", body)
    instruction = (
        f"For {a} and {b}, can the witness claim survive when the body is "
        "an outright contradiction? Answer VALID or INVALID."
    )
    thought = (
        "This is the failure mode for quantifier proofs in first-order logic: if the body is a "
        "contradiction, no witness y can rescue it. The outer quantifier is "
        "irrelevant because the inner formula is false for every assignment, "
        "so the statement fails by a simple countermodel. The limitation is "
        "explicit: a witness argument only works when the body is satisfiable "
        f"for the relevant x. The oracle returns {result}."
    )
    response = (
        f"{'VALID' if result else 'INVALID'} -- a contradictory body cannot "
        "be witnessed."
    )
    return _pack(instruction, thought, response,
                 {"kind": "nested_quantifier", "outer_q": "forall",
                  "outer_var": "x", "inner_q": "exists", "inner_var": "y",
                  "body": body, "claim": result})
