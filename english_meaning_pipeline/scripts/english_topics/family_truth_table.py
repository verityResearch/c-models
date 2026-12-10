"""Boolean Logic and Truth Tables -- COMPLEXITY-TIERED (0..3) English logic family.

Each sample poses a propositional-logic evaluation whose answer is a PROVABLE TRUTH:
the conclusion is computed by the deterministic ``logic_oracle`` and embedded in a
``_check`` record, so the triplet is verified (not merely judged) before any LLM
judge runs. The ``thought`` trace is a substantive derivation citing propositional
logic / formal connectives, so it passes the deterministic ``verify_thought`` gate.

  Level 0 -- single binary connective over 2 variables (direct evaluation).
  Level 1 -- an implication with a negated/compound consequent over 3 variables.
  Level 2 -- a biconditional between two compound sub-expressions over 4 variables.
  Level 3 -- a tautology decision over a compound schema (enumerate all rows).
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from logic_oracle import eval_bool, is_tautology

_TOPIC = "Formal Logic: Boolean Logic and Truth Tables"
_VARS = ["P", "Q", "R", "S"]


def _bit(idx, i):
    return bool((idx >> i) & 1)


def _tf(b):
    return "True" if b else "False"


def _pack(instruction, thought, response, check):
    return {
        "instruction": instruction,
        "thought": thought,
        "response": response,
        "topic": _TOPIC,
        "_check": check,
    }


def family_truth_table(idx, complexity=0):
    complexity = max(0, min(int(complexity), 3))
    if complexity == 0:
        return _level0(idx)
    if complexity == 1:
        return _level1(idx)
    if complexity == 2:
        return _level2(idx)
    return _level3(idx)


def _level0(idx):
    p, q = _bit(idx, 0), _bit(idx, 1)
    conj = (idx % 2 == 0)
    sym, word, expr = (("∧", "conjunction", "P and Q") if conj
                       else ("∨", "disjunction", "P or Q"))
    env = {"P": p, "Q": q}
    value = eval_bool(expr, env)
    disp = f"(P {sym} Q)"
    instruction = (
        f"In propositional logic, let P = {_tf(p)} and Q = {_tf(q)}. "
        f"Evaluate the expression {disp} and state whether it is True or False."
    )
    rule = ("a conjunction is true exactly when BOTH operands are true" if conj
            else "a disjunction is true exactly when AT LEAST ONE operand is true")
    thought = (
        f"By propositional logic, {rule}. The {word} {disp} therefore depends on the "
        f"two operands. Substituting P = {_tf(p)} and Q = {_tf(q)}: the {word} "
        f"evaluates to {_tf(value)}."
    )
    response = f"{disp} evaluates to {_tf(value)}."
    return _pack(instruction, thought, response,
                 {"kind": "boolean_eval", "expr": expr, "env": env, "claim": value})


def _level1(idx):
    p, q, r = _bit(idx, 0), _bit(idx, 1), _bit(idx, 2)
    # P -> (Q ∧ ¬R) ; implication A->B == (not A) or B
    expr = "(not P) or (Q and not R)"
    env = {"P": p, "Q": q, "R": r}
    value = eval_bool(expr, env)
    disp = "(P → (Q ∧ ¬R))"
    consequent = eval_bool("Q and not R", env)
    instruction = (
        f"In propositional logic, let P = {_tf(p)}, Q = {_tf(q)}, R = {_tf(r)}. "
        f"Evaluate the implication {disp} and state True or False."
    )
    thought = (
        f"An implication A → B is false only when the antecedent A is true and the "
        f"consequent B is false (propositional logic). Here the antecedent is "
        f"P = {_tf(p)}; the consequent (Q ∧ ¬R) with Q = {_tf(q)}, ¬R = {_tf(not r)} "
        f"evaluates to {_tf(consequent)}. Since "
        + ("the antecedent is False, the implication is vacuously True"
           if not p else
           f"the antecedent is True, the implication takes the consequent's value")
        + f", the whole expression is {_tf(value)}."
    )
    response = f"{disp} evaluates to {_tf(value)}."
    return _pack(instruction, thought, response,
                 {"kind": "boolean_eval", "expr": expr, "env": env, "claim": value})


def _level2(idx):
    p, q, r, s = _bit(idx, 0), _bit(idx, 1), _bit(idx, 2), _bit(idx, 3)
    left, right = "(P and Q)", "(R or not S)"
    # biconditional L <-> R
    expr = f"({left} and {right}) or (not {left} and not {right})"
    env = {"P": p, "Q": q, "R": r, "S": s}
    value = eval_bool(expr, env)
    lval, rval = eval_bool(left, env), eval_bool(right, env)
    disp = "((P ∧ Q) ↔ (R ∨ ¬S))"
    instruction = (
        f"In propositional logic, let P = {_tf(p)}, Q = {_tf(q)}, R = {_tf(r)}, "
        f"S = {_tf(s)}. Evaluate the biconditional {disp} and state True or False."
    )
    thought = (
        f"A biconditional X ↔ Y is true exactly when X and Y share the same truth "
        f"value (propositional logic). Left side (P ∧ Q) = {_tf(lval)}; right side "
        f"(R ∨ ¬S), with ¬S = {_tf(not s)}, = {_tf(rval)}. The two sides "
        + ("agree" if lval == rval else "differ")
        + f", so the biconditional is {_tf(value)}."
    )
    response = f"{disp} evaluates to {_tf(value)}."
    return _pack(instruction, thought, response,
                 {"kind": "boolean_eval", "expr": expr, "env": env, "claim": value})


def _level3(idx):
    # Decide whether a compound schema is a tautology. Alternate between a genuine
    # tautology and a contingent schema so the answer varies with idx.
    taut = (idx % 2 == 0)
    if taut:
        expr, disp = "(not P) or (P or Q)", "(¬P ∨ (P ∨ Q))"
    else:
        expr, disp = "(P or Q) and (not P)", "((P ∨ Q) ∧ ¬P)"
    variables = ["P", "Q"]
    value = is_tautology(expr, variables)
    instruction = (
        f"In propositional logic, determine whether the schema {disp} is a TAUTOLOGY "
        f"(true under every assignment of P and Q). Answer Yes or No."
    )
    thought = (
        f"A schema is a tautology iff it is true in every row of its truth table "
        f"(propositional logic). Enumerating all four assignments of P and Q and "
        f"evaluating {disp} shows it is "
        + ("true in every row" if value else "false in at least one row")
        + f"; therefore it is {'a tautology' if value else 'not a tautology'}."
    )
    response = f"{'Yes' if value else 'No'} — {disp} is {'a tautology' if value else 'not a tautology'}."
    return _pack(instruction, thought, response,
                 {"kind": "tautology", "expr": expr, "variables": variables, "claim": value})
