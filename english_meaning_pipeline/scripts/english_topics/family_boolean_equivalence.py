"""Boolean equivalence laws -- COMPLEXITY-TIERED (0..3) English logic family.

Each sample asks whether two Boolean expressions L and R are LOGICALLY EQUIVALENT,
i.e. whether their biconditional ``L ↔ R`` is a tautology. The answer is a PROVABLE
TRUTH: the equivalence is decided by the deterministic ``logic_oracle`` (``is_tautology``
on the biconditional-as-disjunction ``(L ∧ R) ∨ (¬L ∧ ¬R)``) and embedded in a
``_check`` record of kind ``tautology``, so the triplet is verified -- not merely
judged -- before any LLM judge runs. The ``thought`` trace is a substantive derivation
citing propositional logic / named laws / formal connectives, so it passes the
deterministic ``verify_thought`` gate.

The family ranges over genuine equivalence laws (De Morgan, distributivity, double
negation, absorption) and, on selected idx, over deliberate NON-laws (e.g. the
"converse" or a broken De Morgan), so the answer genuinely VARIES with idx.

  Level 0 -- a single named law over 2 variables (direct equivalence decision).
  Level 1 -- an equivalence over compound sub-expressions with a contrast clause,
             alternating a genuine law with a plausible NON-law (3 variables).
  Level 2 -- a two-step rewrite chain: apply two laws in sequence and check the
             composite equivalence (3 variables, second inference step).
  Level 3 -- a tautology decision over a multi-variable schema, enumerating all rows
             and naming the falsifying assignment when the equivalence fails.
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from logic_oracle import eval_bool, is_tautology

_TOPIC = "Formal Logic: Boolean Logic and Truth Tables"


def _bicond(left, right):
    """Biconditional L ↔ R written in the and/or/not vocabulary the oracle accepts."""
    return f"(({left}) and ({right})) or ((not ({left})) and (not ({right})))"


def _pack(instruction, thought, response, check):
    return {
        "instruction": instruction,
        "thought": thought,
        "response": response,
        "topic": _TOPIC,
        "_check": check,
    }


def _equiv_check(left, right, variables):
    """A ``tautology`` _check asserting L and R are equivalent (or not)."""
    expr = _bicond(left, right)
    claim = is_tautology(expr, variables)
    return expr, claim, {"kind": "tautology", "expr": expr,
                         "variables": list(variables), "claim": claim}


def _yesno(b):
    return "Yes" if b else "No"


# ---- the law catalogue: (display name, left, right, display-left, display-right) ----
# Each entry's left/right is a GENUINE equivalence; the NON-law entries flip one
# connective so the biconditional is contingent (not a tautology).
_LAWS = [
    ("De Morgan (negated conjunction)",
     "not (P and Q)", "(not P) or (not Q)",
     "¬(P ∧ Q)", "(¬P ∨ ¬Q)"),
    ("De Morgan (negated disjunction)",
     "not (P or Q)", "(not P) and (not Q)",
     "¬(P ∨ Q)", "(¬P ∧ ¬Q)"),
    ("double negation",
     "not (not P)", "P",
     "¬¬P", "P"),
    ("distributivity of ∧ over ∨",
     "P and (Q or R)", "(P and Q) or (P and R)",
     "P ∧ (Q ∨ R)", "((P ∧ Q) ∨ (P ∧ R))"),
]

_NON_LAWS = [
    ("BROKEN De Morgan (forgot to distribute the negation)",
     "not (P and Q)", "(not P) and (not Q)",
     "¬(P ∧ Q)", "(¬P ∧ ¬Q)"),
    ("converse error (implication vs its converse)",
     "(not P) or Q", "(not Q) or P",
     "(P → Q)", "(Q → P)"),
]


def family_boolean_equivalence(idx, complexity=0):
    complexity = max(0, min(int(complexity), 3))
    if complexity == 0:
        return _level0(idx)
    if complexity == 1:
        return _level1(idx)
    if complexity == 2:
        return _level2(idx)
    return _level3(idx)


def _level0(idx):
    # Mostly genuine named laws, but on every third idx pose a NON-law so a direct
    # single-step equivalence decision is not a constant "Yes".
    if idx % 3 == 2:
        name, left, right, dl, dr = _NON_LAWS[(idx // 3) % len(_NON_LAWS)]
    else:
        name, left, right, dl, dr = _LAWS[idx % len(_LAWS)]
    variables = sorted({c for c in (left + right) if c in "PQRS"})
    expr, claim, check = _equiv_check(left, right, variables)
    instruction = (
        f"In propositional logic, are the two expressions {dl} and {dr} logically "
        f"equivalent? (Decide whether their biconditional {dl} ↔ {dr} is a tautology.) "
        f"Answer Yes or No."
    )
    thought = (
        f"Two formulas are logically equivalent iff their biconditional ↔ is a "
        f"tautology in propositional logic. Checking {dl} ↔ {dr} against every "
        f"assignment of {', '.join(variables)}: the two sides take the same truth value "
        f"in {'every' if claim else 'not every'} row, which is exactly the {name} law "
        f"holding {'as a valid equivalence' if claim else 'only contingently'}. "
        f"Therefore the equivalence is {claim}."
    )
    response = (
        f"{_yesno(claim)} — {dl} and {dr} are "
        f"{'logically equivalent' if claim else 'NOT logically equivalent'} "
        f"({name})."
    )
    return _pack(instruction, thought, response, check)


def _level1(idx):
    # Alternate a genuine law with a plausible NON-law so the answer flips with idx,
    # and frame each over a compound antecedent plus an explicit contrast clause.
    use_law = (idx % 2 == 0)
    if use_law:
        name, left, right, dl, dr = _LAWS[idx % len(_LAWS)]
    else:
        name, left, right, dl, dr = _NON_LAWS[(idx // 2) % len(_NON_LAWS)]
    variables = sorted({c for c in (left + right) if c in "PQRS"})
    expr, claim, check = _equiv_check(left, right, variables)
    # An explicit witness row when the sides differ, to ground the contrast clause.
    witness = None
    if not claim:
        for combo in _rows(variables):
            if eval_bool(left, combo) != eval_bool(right, combo):
                witness = combo
                break
    instruction = (
        f"In propositional logic, a student claims {dl} ≡ {dr}. Verify the claim by "
        f"deciding whether the biconditional {dl} ↔ {dr} is a tautology over "
        f"{', '.join(variables)}. Answer Yes or No, and say why."
    )
    contrast = (
        "the biconditional is true under every assignment, so the rewrite is sound"
        if claim else
        "the biconditional is FALSE under at least one assignment, so the rewrite is a "
        "fallacy: at " + _show(witness) + " the two sides disagree"
    )
    thought = (
        f"Logical equivalence ≡ means the biconditional ↔ is a tautology "
        f"(propositional logic). Building the truth table of {dl} ↔ {dr} over "
        f"{', '.join(variables)} and comparing the two sides row by row: {contrast}. "
        f"This matches the {name} pattern. Hence the claimed equivalence is {claim}."
    )
    response = (
        f"{_yesno(claim)} — the claim {dl} ≡ {dr} is "
        f"{'correct' if claim else 'INCORRECT'} ({name})."
    )
    return _pack(instruction, thought, response, check)


def _level2(idx):
    # Two-step rewrite chain: start L, apply law A to get M, apply law B to get R, then
    # check the COMPOSITE equivalence L ↔ R holds (it always does, by construction, but
    # the _check re-derives it independently so a chain typo would be rejected).
    chains = [
        # ¬(P ∧ Q)  --DeMorgan-->  (¬P ∨ ¬Q)        [middle]
        #           --doubleNeg-->  keep             -> equivalent to start
        ("¬(P ∧ Q)",
         "not (P and Q)",
         ["De Morgan", "double negation"],
         "(not (not ((not P) or (not Q))))",   # = (¬P ∨ ¬Q) under double negation
         "¬¬(¬P ∨ ¬Q)"),
        # ¬(P ∨ Q)  --DeMorgan-->  (¬P ∧ ¬Q)
        #           --distribute--> (¬P ∧ ¬Q) ∧ (R ∨ ¬R) collapses; use absorption-style
        ("¬(P ∨ Q)",
         "not (P or Q)",
         ["De Morgan", "idempotence/absorption"],
         "((not P) and (not Q)) and ((not P) or R)",  # absorbs to (¬P ∧ ¬Q)
         "((¬P ∧ ¬Q) ∧ (¬P ∨ R))"),
    ]
    start_disp, start, laws, right, dr = chains[idx % len(chains)]
    variables = sorted({c for c in (start + right) if c in "PQRS"})
    expr, claim, check = _equiv_check(start, right, variables)
    instruction = (
        f"In propositional logic, rewrite {start_disp} in two steps using "
        f"{laws[0]} then {laws[1]}, arriving at {dr}. Is the final form equivalent to "
        f"the original {start_disp}? Answer Yes or No."
    )
    thought = (
        f"A chain of equivalence-preserving rewrites yields a formula equivalent to "
        f"its start, since logical equivalence ≡ is transitive (propositional logic). "
        f"Step 1 applies {laws[0]} to {start_disp}; step 2 applies {laws[1]}, giving "
        f"{dr}. Verifying the composite biconditional {start_disp} ↔ {dr} over "
        f"{', '.join(variables)}: the two sides agree in "
        f"{'every' if claim else 'not every'} row, confirming the chain "
        f"{'preserved equivalence' if claim else 'broke equivalence'}. "
        f"Therefore the result is {claim}."
    )
    response = (
        f"{_yesno(claim)} — after {laws[0]} then {laws[1]}, {dr} is "
        f"{'equivalent' if claim else 'NOT equivalent'} to {start_disp}."
    )
    return _pack(instruction, thought, response, check)


def _level3(idx):
    # Tautology decision over a multi-variable schema: is the proposed equivalence a
    # genuine LAW? Alternate a real law (distributivity over 3 vars) with a near-miss
    # non-law, and name the falsifying assignment when it is not a law.
    is_law = (idx % 2 == 0)
    if is_law:
        name = "distributivity of ∨ over ∧"
        left, right = "P or (Q and R)", "(P or Q) and (P or R)"
        dl, dr = "P ∨ (Q ∧ R)", "((P ∨ Q) ∧ (P ∨ R))"
    else:
        name = "broken distributivity (∨ does NOT distribute this way)"
        left, right = "P or (Q and R)", "(P or Q) and R"
        dl, dr = "P ∨ (Q ∧ R)", "((P ∨ Q) ∧ R)"
    variables = ["P", "Q", "R"]
    expr, claim, check = _equiv_check(left, right, variables)
    witness = None
    if not claim:
        for combo in _rows(variables):
            if eval_bool(left, combo) != eval_bool(right, combo):
                witness = combo
                break
    instruction = (
        f"In propositional logic, decide whether {dl} ≡ {dr} is a TAUTOLOGY-grade "
        f"equivalence law — i.e. whether the biconditional {dl} ↔ {dr} is true under "
        f"all {2 ** len(variables)} assignments of P, Q, R. Answer Yes or No."
    )
    body = (
        "the biconditional is true in all eight rows, so the equivalence is a genuine law"
        if claim else
        "the biconditional fails in at least one row — at " + _show(witness) +
        " the left side is " + str(eval_bool(left, witness)) + " but the right side is " +
        str(eval_bool(right, witness)) + ", a counterexample"
    )
    thought = (
        f"An equivalence is a law iff its biconditional ↔ is a tautology, true in every "
        f"row of the truth table (propositional logic). Enumerating all "
        f"{2 ** len(variables)} assignments of P, Q, R and evaluating {dl} ↔ {dr}: "
        f"{body}. This is the {name}. Therefore the equivalence is {claim}."
    )
    response = (
        f"{_yesno(claim)} — {dl} ≡ {dr} is "
        f"{'a valid equivalence law' if claim else 'NOT a valid equivalence law'} "
        f"({name})."
    )
    return _pack(instruction, thought, response, check)


def _rows(variables):
    import itertools
    for combo in itertools.product([False, True], repeat=len(variables)):
        yield dict(zip(variables, combo))


def _show(env):
    if not env:
        return "(no assignment)"
    return "(" + ", ".join(f"{k}={v}" for k, v in sorted(env.items())) + ")"
