"""Contrapositive equivalence -- COMPLEXITY-TIERED (0..3) English logic family.

Topic: "Formal Logic: Propositional Logic in Natural Language".

Every sample exploits the classical equivalence

    (P -> Q)  ==  (not Q -> not P)              [contrapositive law]

which, written in the oracle's connective vocabulary (implication A -> B is
``(not A) or B``), is the tautology

    biconditional( (not P) or Q , (not (not Q)) or (not P) )

That biconditional is embedded as a ``kind='tautology'`` ``_check`` over P, Q
so ``logic_oracle.check_record`` re-derives it independently of the prose -- the
conclusion is a *provable truth*, not merely judge-plausible. Each tier is a
structurally-distinct derivation citing propositional logic / the contrapositive
/ biconditional, so it passes ``verify_thought(require_citation=True)``.

  Level 0 -- bare statement of the contrapositive equivalence as a tautology.
  Level 1 -- apply the law to a concrete natural-language conditional, then
             also evaluate the conditional under a specific assignment.
  Level 2 -- contrast the (valid) contrapositive with the (invalid) converse,
             showing only the contrapositive is the equivalent tautology.
  Level 3 -- a two-step chain: hypothetical syllogism then contrapose the chain.
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from logic_oracle import eval_bool, is_tautology

_TOPIC = "Formal Logic: Propositional Logic in Natural Language"

# Implication A -> B as a disjunction, and the biconditional of two
# sub-expressions, both in the oracle's and/or/not vocabulary.
def _impl(a, b):
    return f"((not {a}) or {b})"


def _bicond(left, right):
    return f"(({left} and {right}) or (not {left} and not {right}))"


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


# Pools of concrete natural-language conditionals, indexed by idx so the surface
# wording varies while the underlying form (P -> Q) is constant.
_CONDITIONALS = [
    ("it is raining", "the ground is wet"),
    ("the alarm sounds", "everyone evacuates"),
    ("a number is divisible by four", "it is even"),
    ("the switch is on", "the bulb glows"),
    ("she studies hard", "she passes the exam"),
    ("the bridge is icy", "it is dangerous"),
]


def family_contrapositive(idx, complexity=0):
    complexity = max(0, min(int(complexity), 3))
    if complexity == 0:
        return _level0(idx)
    if complexity == 1:
        return _level1(idx)
    if complexity == 2:
        return _level2(idx)
    return _level3(idx)


def _level0(idx):
    """Bare contrapositive equivalence stated as a tautology over P, Q."""
    # Optionally swap the named atoms so wording varies with idx; the form holds.
    a, b = ("P", "Q") if (idx % 2 == 0) else ("Q", "P")
    impl = _impl(a, b)                          # a -> b
    contra = _impl(f"(not {b})", f"(not {a})")  # not b -> not a
    expr = _bicond(impl, contra)
    variables = ["P", "Q"]
    value = is_tautology(expr, variables)       # always True (the law)
    instruction = (
        f"In propositional logic, decide whether the conditional "
        f"\"{a} → {b}\" is logically equivalent to its contrapositive "
        f"\"¬{b} → ¬{a}\". Answer Yes or No."
    )
    thought = (
        f"By propositional logic, the contrapositive law states that an "
        f"implication {a} → {b} is equivalent to ¬{b} → ¬{a}. "
        f"Rewriting each implication as a disjunction ({a} → {b} ≡ "
        f"¬{a} ∨ {b}; ¬{b} → ¬{a} ≡ {b} ∨ ¬{a}), "
        f"both reduce to the same disjunction, so their biconditional is a "
        f"tautology -- true under every assignment of {a} and {b}."
    )
    response = (
        f"Yes — {a} → {b} is logically equivalent to "
        f"¬{b} → ¬{a} (the contrapositive); the biconditional is a tautology."
    )
    return _pack(instruction, thought, response,
                 {"kind": "tautology", "expr": expr, "variables": variables, "claim": value})


def _level1(idx):
    """Apply the law to a concrete sentence AND evaluate the conditional under
    a specific assignment (adds a second, evaluative step)."""
    ante, cons = _CONDITIONALS[idx % len(_CONDITIONALS)]
    p, q = _bit(idx, 0), _bit(idx, 1)
    impl = _impl("P", "Q")
    cond_val = eval_bool(impl, {"P": p, "Q": q})
    # The _check confirms the equivalence (the law), the load-bearing claim.
    contra = _impl("(not Q)", "(not P)")
    expr = _bicond(impl, contra)
    variables = ["P", "Q"]
    value = is_tautology(expr, variables)
    instruction = (
        f"Let P = \"{ante}\" and Q = \"{cons}\", and consider the conditional "
        f"\"If P then Q\". (a) State its contrapositive. (b) With P = {_tf(p)} "
        f"and Q = {_tf(q)}, evaluate the conditional. Confirm the conditional and "
        f"its contrapositive are logically equivalent."
    )
    thought = (
        f"In propositional logic the conditional is P → Q. Its contrapositive "
        f"is ¬Q → ¬P, i.e. \"if not ({cons}) then not ({ante})\". The "
        f"contrapositive law makes P → Q and ¬Q → ¬P equivalent, since "
        f"both reduce to ¬P ∨ Q, so their biconditional is a tautology. "
        f"Evaluating P → Q at P = {_tf(p)}, Q = {_tf(q)}: an implication is "
        f"false only when the antecedent is true and the consequent false, so "
        f"here it is {_tf(cond_val)}."
    )
    response = (
        f"(a) Contrapositive: \"if not {cons} then not {ante}\". "
        f"(b) With P = {_tf(p)}, Q = {_tf(q)} the conditional is {_tf(cond_val)}. "
        f"P → Q and its contrapositive ¬Q → ¬P are logically equivalent."
    )
    return _pack(instruction, thought, response,
                 {"kind": "tautology", "expr": expr, "variables": variables, "claim": value})


def _level2(idx):
    """Contrast the valid contrapositive against the invalid converse: only the
    contrapositive's biconditional is a tautology; the converse's is not."""
    ante, cons = _CONDITIONALS[idx % len(_CONDITIONALS)]
    impl = _impl("P", "Q")
    contra = _impl("(not Q)", "(not P)")        # not Q -> not P  (equivalent)
    converse = _impl("Q", "P")                  # Q -> P          (NOT equivalent)
    variables = ["P", "Q"]
    contra_expr = _bicond(impl, contra)
    converse_expr = _bicond(impl, converse)
    contra_taut = is_tautology(contra_expr, variables)      # True
    converse_taut = is_tautology(converse_expr, variables)  # False
    # Two checks would be ideal but the contract embeds one; assert the
    # discriminating claim: contrapositive equivalence is the tautology.
    instruction = (
        f"For the conditional \"if {ante} then {cons}\" (P → Q), two candidate "
        f"\"equivalents\" are proposed: the contrapositive ¬Q → ¬P and the "
        f"converse Q → P. In propositional logic, which one is genuinely "
        f"equivalent to the original? Justify why the other is not."
    )
    thought = (
        f"By propositional logic, P → Q ≡ ¬P ∨ Q. The contrapositive "
        f"¬Q → ¬P ≡ Q ∨ ¬P, which is the same disjunction, so its "
        f"biconditional with P → Q is a tautology -- they are equivalent. The "
        f"converse Q → P ≡ ¬Q ∨ P is a different disjunction; its "
        f"biconditional with P → Q is false at P = True, Q = False, where "
        f"P → Q is False while Q → P is True, so the converse is NOT "
        f"equivalent. Only the contrapositive is."
    )
    response = (
        f"The contrapositive ¬Q → ¬P is logically equivalent to P → Q "
        f"(biconditional is a tautology). The converse Q → P is not -- it "
        f"differs at P = True, Q = False -- so affirming the converse is a "
        f"fallacy. Only the contrapositive preserves the conditional."
    )
    return _pack(instruction, thought, response,
                 {"kind": "tautology", "expr": contra_expr, "variables": variables,
                  "claim": contra_taut})


def _level3(idx):
    """Two-step chain: hypothetical syllogism (P->Q, Q->R |= P->R) then
    contrapose the resulting chain to ¬R -> ¬P. Embeds the contrapositive of the
    composed chain as the tautology check over P, R (with Q existentially gone)."""
    a, b, c = _CONDITIONALS[idx % len(_CONDITIONALS)][0], \
        _CONDITIONALS[(idx + 1) % len(_CONDITIONALS)][0], \
        _CONDITIONALS[(idx + 2) % len(_CONDITIONALS)][0]
    chain = _impl("P", "R")                     # composed conclusion P -> R
    contra_chain = _impl("(not R)", "(not P)")  # contrapositive of the chain
    expr = _bicond(chain, contra_chain)
    variables = ["P", "R"]
    value = is_tautology(expr, variables)       # True (contrapositive law)
    instruction = (
        f"Given the premises \"if P then Q\" and \"if Q then R\" (with "
        f"P = \"{a}\", Q = \"{b}\", R = \"{c}\"), derive the strongest conditional "
        f"linking P and R, then state its contrapositive and confirm the two are "
        f"logically equivalent."
    )
    thought = (
        f"Step 1 (hypothetical syllogism / chain rule of propositional logic): "
        f"from P → Q and Q → R we infer P → R. Step 2 (contrapositive law): "
        f"P → R is equivalent to ¬R → ¬P, because both rewrite to the "
        f"disjunction ¬P ∨ R. Hence the biconditional (P → R) ↔ "
        f"(¬R → ¬P) is a tautology -- true under every assignment of P and R."
    )
    response = (
        f"By hypothetical syllogism, P → R (\"if {a} then {c}\"). Its "
        f"contrapositive is ¬R → ¬P (\"if not {c} then not {a}\"), and the "
        f"two are logically equivalent: their biconditional is a tautology."
    )
    return _pack(instruction, thought, response,
                 {"kind": "tautology", "expr": expr, "variables": variables, "claim": value})
