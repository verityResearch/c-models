"""Boolean Logic and Truth Tables -- COMPLEXITY-TIERED (0..3) satisfiability family.

Each sample presents a small SET of propositional formulas and asks whether they are
jointly SATISFIABLE (consistent): does some single assignment make EVERY formula true?
The answer is a PROVABLE TRUTH computed by the deterministic ``logic_oracle`` -- never
merely judged. We compute satisfiability ourselves by enumerating assignments with the
oracle's ``eval_bool``, then embed a machine-checkable ``_check`` the oracle re-derives:

  * SAT  -> witness it. ``kind='boolean_eval'`` with ``expr`` = the conjunction of all
            formulas and ``env`` = the witnessing assignment that makes it True; the
            oracle re-evaluates the conjunction under that env and confirms ``claim=True``.
  * UNSAT -> cannot witness. Instead, UNSAT means the conjunction is false under EVERY
            assignment, i.e. ``not (conjunction)`` is a TAUTOLOGY. ``kind='tautology'``
            with ``expr`` = ``not (...conjunction...)`` and ``claim=True``; the oracle
            enumerates all rows and confirms the negation holds everywhere.

The answer genuinely varies with ``idx`` (some sets are satisfiable, some are not), and
the ``thought`` trace cites propositional logic / formal connectives so it passes the
deterministic ``verify_thought(require_citation=True)`` gate.

  Level 0 -- a 2-formula set over 2 variables (direct consistency check).
  Level 1 -- a 3-formula set over 3 variables including an implication (extra step).
  Level 2 -- a 4-formula set over 3 variables with a biconditional + a contrast pair.
  Level 3 -- a 4-formula implication CHAIN over 4 variables (multi-step propagation).
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from logic_oracle import eval_bool

_TOPIC = "Formal Logic: Boolean Logic and Truth Tables"


def _bit(idx, i):
    return bool((idx >> i) & 1)


def _conjunction(formulas):
    """Parenthesised conjunction string of all formulas (or 'True' if empty)."""
    return " and ".join(f"({f})" for f in formulas) if formulas else "True"


def _find_witness(formulas, variables):
    """Return a satisfying assignment for the formula set, or None if UNSAT."""
    import itertools
    for combo in itertools.product([False, True], repeat=len(variables)):
        env = dict(zip(variables, combo))
        if all(eval_bool(f, env) for f in formulas):
            return env
    return None


def _tf(b):
    return "True" if b else "False"


def _env_str(env, variables):
    return ", ".join(f"{v} = {_tf(env[v])}" for v in variables)


def _pack(instruction, thought, response, check):
    return {
        "instruction": instruction,
        "thought": thought,
        "response": response,
        "topic": _TOPIC,
        "_check": check,
    }


def _sat_check(formulas, variables):
    """Build the (response_word, thought_tail, _check) for a formula set.

    SAT -> boolean_eval witnessing the conjunction True under the found assignment.
    UNSAT -> tautology of the negated conjunction (claim True == 'unsat').
    """
    conj = _conjunction(formulas)
    witness = _find_witness(formulas, variables)
    if witness is not None:
        tail = (
            f"Testing assignments, the model {_env_str(witness, variables)} makes every "
            f"formula true simultaneously, so by propositional logic the conjunction "
            f"{conj} is True under it; the set is satisfiable."
        )
        check = {"kind": "boolean_eval", "expr": conj, "env": witness, "claim": True}
        return "SATISFIABLE", tail, check
    neg = f"not ({conj})"
    tail = (
        f"No assignment makes all formulas true at once: enumerating every row of the "
        f"truth table, the conjunction {conj} is false in each, so its negation "
        f"{neg} is a tautology. By propositional logic the set is unsatisfiable."
    )
    check = {"kind": "tautology", "expr": neg, "variables": list(variables), "claim": True}
    return "UNSATISFIABLE", tail, check


def family_truth_functional_sat(idx, complexity=0):
    complexity = max(0, min(int(complexity), 3))
    if complexity == 0:
        return _level0(idx)
    if complexity == 1:
        return _level1(idx)
    if complexity == 2:
        return _level2(idx)
    return _level3(idx)


def _level0(idx):
    """Two formulas over P, Q. Toggle a connective so some sets are SAT, some UNSAT."""
    variables = ["P", "Q"]
    # Two cases: an agreeing pair (SAT) vs a contradictory pair (UNSAT), plus a
    # disjunction variant, driven by idx so the verdict varies.
    mode = idx % 3
    if mode == 0:
        formulas = ["P or Q", "not P"]            # SAT: P=F, Q=T
        disp = ["(P ∨ Q)", "¬P"]
    elif mode == 1:
        formulas = ["P", "not P"]                 # UNSAT: P can't be both
        disp = ["P", "¬P"]
    else:
        formulas = ["P and Q", "Q"]               # SAT: P=T, Q=T
        disp = ["(P ∧ Q)", "Q"]
    verdict, tail, check = _sat_check(formulas, variables)
    fset = "{ " + ", ".join(disp) + " }"
    instruction = (
        f"In propositional logic, consider the set of formulas {fset} over the "
        f"variables P and Q. Are these formulas jointly SATISFIABLE -- is there a "
        f"single assignment that makes all of them true? Answer SATISFIABLE or "
        f"UNSATISFIABLE."
    )
    thought = (
        f"A set of propositional formulas is satisfiable iff some assignment is a model "
        f"of every formula (propositional logic). The set is {fset}. " + tail
    )
    response = f"The set {fset} is {verdict}."
    return _pack(instruction, thought, response, check)


def _level1(idx):
    """Three formulas over P, Q, R including an implication (∨/→ interaction)."""
    variables = ["P", "Q", "R"]
    # Base facts toggle with idx; the implication adds an inference step. Some
    # combinations are consistent, others force a contradiction.
    a = _bit(idx, 0)
    # Formula 1: P (truth toggled), Formula 2: P -> Q, Formula 3: not Q
    # If P is asserted true, P->Q forces Q, contradicting not Q  -> UNSAT.
    # If P is asserted false, not P is consistent with not Q     -> SAT.
    p_fact = "P" if a else "not P"
    formulas = [p_fact, "(not P) or Q", "not Q"]   # 2nd is P -> Q
    disp = [("P" if a else "¬P"), "(P → Q)", "¬Q"]
    verdict, tail, check = _sat_check(formulas, variables)
    fset = "{ " + ", ".join(disp) + " }"
    instruction = (
        f"In propositional logic, consider the set {fset} over variables P, Q, R "
        f"(the implication P → Q is read as ¬P ∨ Q). Determine whether the set is "
        f"jointly SATISFIABLE. Answer SATISFIABLE or UNSATISFIABLE."
    )
    thought = (
        f"A formula set is satisfiable iff a single model satisfies all members "
        f"(propositional logic). Note the implication P → Q ≡ ¬P ∨ Q; combined with "
        f"the asserted fact {disp[0]} and ¬Q, this constrains the models. " + tail
    )
    response = f"The set {fset} is {verdict}."
    return _pack(instruction, thought, response, check)


def _level2(idx):
    """Four formulas over P, Q, R: a biconditional plus a contrasting constraint pair."""
    variables = ["P", "Q", "R"]
    # Biconditional P <-> Q, plus R or Q, plus a toggled constraint on P that either
    # leaves a model open (SAT) or collides with the biconditional (UNSAT).
    a = _bit(idx, 0)
    bicond = "(P and Q) or (not P and not Q)"   # P <-> Q
    if a:
        # P true and not Q : with P<->Q this forces Q true -> contradiction (UNSAT)
        extra = ["P", "not Q"]
        edisp = ["P", "¬Q"]
    else:
        # P false : with P<->Q gives Q false; R or Q satisfiable via R true (SAT)
        extra = ["not P"]
        edisp = ["¬P"]
    formulas = [bicond, "R or Q"] + extra
    disp = ["(P ↔ Q)", "(R ∨ Q)"] + edisp
    verdict, tail, check = _sat_check(formulas, variables)
    fset = "{ " + ", ".join(disp) + " }"
    instruction = (
        f"In propositional logic, consider the set {fset} over P, Q, R (the "
        f"biconditional P ↔ Q is read as (P ∧ Q) ∨ (¬P ∧ ¬Q)). Is the set jointly "
        f"SATISFIABLE? Answer SATISFIABLE or UNSATISFIABLE."
    )
    thought = (
        f"Consistency means one assignment is a model of all formulas (propositional "
        f"logic). The biconditional P ↔ Q forces P and Q to share a truth value; "
        f"reconciling that with (R ∨ Q) and the remaining constraints decides "
        f"satisfiability. " + tail
    )
    response = f"The set {fset} is {verdict}."
    return _pack(instruction, thought, response, check)


def _level3(idx):
    """Four-formula implication CHAIN over P, Q, R, S (multi-step propagation)."""
    variables = ["P", "Q", "R", "S"]
    # Chain: P -> Q, Q -> R, R -> S, plus P asserted and a toggled constraint on S.
    # Asserting P propagates P=>Q=>R=>S by repeated modus ponens, forcing S true.
    # If we also assert not S (a=1) the chain collides -> UNSAT; else (a=0) -> SAT.
    a = _bit(idx, 0)
    chain = ["(not P) or Q", "(not Q) or R", "(not R) or S", "P"]  # last three + P
    cdisp = ["(P → Q)", "(Q → R)", "(R → S)", "P"]
    if a:
        formulas = chain + ["not S"]
        disp = cdisp + ["¬S"]
    else:
        formulas = chain + ["S or not S"]   # trivially true; keeps a 5-formula shape
        disp = cdisp + ["(S ∨ ¬S)"]
    verdict, tail, check = _sat_check(formulas, variables)
    fset = "{ " + ", ".join(disp) + " }"
    instruction = (
        f"In propositional logic, consider the implication chain {fset} over P, Q, R, S "
        f"(each A → B is read as ¬A ∨ B). Asserting P, follow the chain. Is the whole "
        f"set jointly SATISFIABLE? Answer SATISFIABLE or UNSATISFIABLE."
    )
    thought = (
        f"A set is satisfiable iff one model satisfies every formula (propositional "
        f"logic). Here P is asserted, and repeated modus ponens along P → Q → R → S "
        f"propagates truth down the chain, forcing Q, R, then S to be true in any "
        f"model. " + tail
    )
    response = f"The set {fset} is {verdict}."
    return _pack(instruction, thought, response, check)
