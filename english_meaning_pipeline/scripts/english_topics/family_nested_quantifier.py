"""Nested-quantifier alternation — gen-PR iter-1 axis F (3b).

Topic: "Formal Logic: Quantifier Scope and Alternation".

Teaches the ∀∃ alternation-order distinction:

  ∀x ∃y P(x, y)   — for every x, SOME y makes P true (y may depend on x)
  ∃y ∀x P(x, y)   — SOME y makes P true for EVERY x (one y works universally)

The second is strictly stronger; an LLM that gets the order wrong commits a
well-known formal-logic error (sp flagged this in Phase 1b vantage 2026-06-28
T10:35Z: thought_gate's syntactic check doesn't catch quantifier-order errors).

THIRD PATH BEYOND SP'S α/β FRAMING (sp's vantage 2026-06-28T12:51Z): rather
than Z3 (α, pysmt not in repo) or LLM-judge (β, calibration-framework work),
this family uses logic_oracle.nested_quantifier_eval — deterministic
brute-force enumeration over the Boolean domain {False, True}. Decidable +
sound for finite-Boolean-domain quantifier alternation; suitable for the
pedagogical teaching this family targets.

Modal (3c) still needs sp's β — Kripke-frame enumeration is heavier and
generic Boolean enumeration doesn't capture modal accessibility relations.

Structurally-distinct skeletons:

  Level 0 — bare alternation: identify whether `∀x ∃y P(x, y)` ≡ `∃y ∀x P(x, y)`
            for a chosen P. Counter-example shows the alternation matters.
  Level 1 — concrete propositional P: P(x, y) = (x → y); evaluate both
            quantifier orders and show both hold via the constant witness y=True.
  Level 2 — three-variable alternation with a third free variable z:
            ∀x ∃y (P(x, y) ∨ z) — note z's role outside the alternation.
  Level 3 — equivalent alternation: ∀x ∃y P ≡ ∃y ∀x P when P doesn't depend
            on x (P = Q(y)) — degenerate-equivalence case.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from logic_oracle import nested_quantifier_eval  # noqa: E402

_TOPIC = "Formal Logic: Quantifier Scope and Alternation"


def _pack(instruction, thought, response, check):
    return {
        "instruction": instruction,
        "thought": thought,
        "response": response,
        "topic": _TOPIC,
        "_check": check,
    }


def family_nested_quantifier(idx, complexity=0):
    complexity = max(0, min(int(complexity), 3))
    if complexity == 0:
        return _level0(idx)
    if complexity == 1:
        return _level1(idx)
    if complexity == 2:
        return _level2(idx)
    return _level3(idx)


def _level0(idx):
    """Bare alternation: ∀x ∃y P(x,y) vs ∃y ∀x P(x,y). For P(x,y) = x ↔ y
    (biconditional), the first holds (pick y=x) but the second doesn't (no
    single y satisfies for both x=False and x=True)."""
    instruction = (
        "In propositional logic with Boolean variables, consider the formula "
        "P(x, y) = (x ↔ y), i.e. x and y have the same truth value. Two "
        "different orderings of quantifiers:\n"
        "  (A) ∀x ∃y P(x, y) — for every x, there exists some y such that x ↔ y\n"
        "  (B) ∃y ∀x P(x, y) — there exists some y such that for every x, x ↔ y\n"
        "Are (A) and (B) both true? Are they equivalent? Distinguish them."
    )
    thought = (
        "Nested-quantifier alternation in propositional logic: the order of the "
        "universal (∀) and existential (∃) quantifiers is semantically load-"
        "bearing. (A) ∀x ∃y reads 'for every x, SOME y depending on x'; (B) "
        "∃y ∀x reads 'SOME y works for EVERY x — independent of x'. (B) is "
        "STRICTLY STRONGER than (A): (B) ⊨ (A) but (A) ⊭ (B).\n"
        "Evaluate (A): pick x=False; y=False gives False ↔ False = True ✓. "
        "Pick x=True; y=True gives True ↔ True = True ✓. So ∀x ∃y holds — "
        "the witness y depends on x. (A) is TRUE.\n"
        "Evaluate (B): we need a single y that works for BOTH x=False AND "
        "x=True. y=False satisfies x ↔ y for x=False only; y=True satisfies "
        "only for x=True. No single y works for both — there is no universally-"
        "valid witness. (B) is FALSE.\n"
        "Therefore (A) and (B) are NOT equivalent. The alternation order "
        "matters: ∀x ∃y is true but ∃y ∀x is false. This is the canonical "
        "quantifier-order distinction in first-order / nested propositional logic."
    )
    response = (
        "(A) ∀x ∃y (x ↔ y) is TRUE — for every x, the witness y = x makes "
        "the biconditional hold. (B) ∃y ∀x (x ↔ y) is FALSE — no single y "
        "satisfies x ↔ y for both x=False and x=True. The two are NOT "
        "equivalent; ∃y ∀x is strictly stronger than ∀x ∃y, and the order "
        "of quantifiers changes the meaning."
    )
    return _pack(
        instruction, thought, response,
        {
            "kind": "nested_quantifier",
            "outer_q": "forall",
            "outer_var": "x",
            "inner_q": "exists",
            "inner_var": "y",
            "body": "(x and y) or ((not x) and (not y))",  # x ↔ y
            "claim": True,  # ∀x∃y (x↔y) holds
        },
    )


def _level1(idx):
    """Concrete P(x, y) = (x → y) ≡ (¬x ∨ y). Show ∀x∃y holds (pick y=True)
    but ∃y∀x fails (y=False fails for x=True case)."""
    instruction = (
        "Consider P(x, y) = (x → y), i.e. \"x implies y\" (equivalently ¬x ∨ y). "
        "Evaluate both:\n"
        "  (A) ∀x ∃y (x → y) — for every x, there exists some y making x → y\n"
        "  (B) ∃y ∀x (x → y) — there exists some y such that x → y for every x\n"
        "Are both true? Identify which y is the witness in each."
    )
    thought = (
        "Quantifier-alternation evaluation for the implication body x → y in "
        "propositional logic.\n"
        "(A) ∀x ∃y (x → y): for any x, the witness y = True trivially makes "
        "x → True = True (consequent true forces implication true). So ∀x ∃y "
        "holds with witness y = True for every x.\n"
        "(B) ∃y ∀x (x → y): we need a single y making x → y true for EVERY x. "
        "Take y = True: x → True is True for both x = False and x = True. So "
        "y = True is in fact a universally-good witness. ∃y ∀x ALSO holds here.\n"
        "Both (A) and (B) are TRUE for this body (because y = True is a "
        "universally-good witness). The two quantifier orders happen to agree "
        "for this P — though as the prior level (P = x ↔ y) showed, this "
        "agreement is not generic. The body P matters."
    )
    response = (
        "Both (A) and (B) are TRUE. For (A), the witness y = True works for "
        "every x (since x → True is always true). For (B), the SAME witness "
        "y = True works for every x — so a single universally-good y exists, "
        "making ∃y ∀x also true. The two quantifier orders agree HERE because "
        "the body x → y has a constant witness y = True; in general (e.g., "
        "P = x ↔ y), the orders diverge."
    )
    return _pack(
        instruction, thought, response,
        {
            "kind": "nested_quantifier",
            "outer_q": "forall",
            "outer_var": "x",
            "inner_q": "exists",
            "inner_var": "y",
            "body": "(not x) or y",  # x → y
            "claim": True,
        },
    )


def _level2(idx):
    """Three-variable alternation: ∀x ∃y (P(x, y) ∨ z) — the free variable z
    is outside the alternation and must be considered separately."""
    instruction = (
        "Consider ∀x ∃y ((x ↔ y) ∨ z) in propositional logic, where x and y "
        "are bound by the quantifiers and z is a FREE variable. Does the "
        "formula hold (a) for z = True; (b) for z = False? Note the role of z."
    )
    thought = (
        "Three-variable nested alternation with one free variable. The free "
        "variable z is outside the ∀x ∃y alternation; its value determines "
        "the formula's truth before the quantifiers come into play.\n"
        "Case z = True: ((x ↔ y) ∨ True) = True regardless of x, y. So for "
        "every x, pick any y, the body is True. ∀x ∃y holds trivially.\n"
        "Case z = False: ((x ↔ y) ∨ False) = (x ↔ y). For every x, we need "
        "SOME y making x ↔ y true — choose y = x. So ∀x ∃y holds in this "
        "case as well (same witness rule as level 0's ∀x∃y).\n"
        "Therefore ∀x ∃y ((x ↔ y) ∨ z) holds for BOTH z = True AND z = False; "
        "i.e., the formula is TRUE under the universal closure of z. The free "
        "variable z's value affects HOW the body becomes true but not WHETHER "
        "the alternation holds in this case."
    )
    response = (
        "The formula ∀x ∃y ((x ↔ y) ∨ z) holds for both z = True (body trivially "
        "true) and z = False (body reduces to x ↔ y; pick y = x). The free z "
        "is outside the alternation; once z is assigned, the alternation is "
        "checked over (x, y). In both z-cases the ∀x∃y holds, so the formula "
        "is true under universal closure of z."
    )
    return _pack(
        instruction, thought, response,
        {
            "kind": "nested_quantifier",
            "outer_q": "forall",
            "outer_var": "x",
            "inner_q": "exists",
            "inner_var": "y",
            "body": "((x and y) or ((not x) and (not y))) or z",  # (x ↔ y) ∨ z
            "other_vars": ["z"],
            "claim": True,
        },
    )


def _level3(idx):
    """Degenerate equivalence: ∀x ∃y Q(y) ≡ ∃y ∀x Q(y) when the body doesn't
    depend on x. The two orderings ARE equivalent in this case, illustrating
    when alternation order doesn't matter — a useful contrast to the
    generic non-equivalence in level 0."""
    instruction = (
        "Consider Q(y) = y (just the variable y itself; doesn't depend on x). "
        "Are ∀x ∃y Q(y) and ∃y ∀x Q(y) equivalent here? Why is this DIFFERENT "
        "from the level-0 case where the body depended on both x and y?"
    )
    thought = (
        "When the body of a nested quantifier doesn't depend on x, the outer "
        "∀x is vacuous over the inner-quantification's truth value. Both "
        "∀x ∃y Q(y) and ∃y ∀x Q(y) reduce to ∃y Q(y) — there exists some y "
        "such that Q(y). For Q(y) = y (the variable itself), this asks: "
        "is there a y for which y is True? Yes: y = True. So both forms are "
        "TRUE and the two quantifier orders are EQUIVALENT for this body.\n"
        "Contrast with level 0 where Q(x, y) = (x ↔ y) DID depend on x; "
        "there ∀x∃y was true (y = x) but ∃y∀x was false (no single y matches "
        "both x values). The dependency of the body on x is what makes "
        "quantifier-order alternation matter; when the body is independent "
        "of x, the orderings collapse."
    )
    response = (
        "For Q(y) = y, both ∀x ∃y Q(y) and ∃y ∀x Q(y) reduce to ∃y Q(y), "
        "which is TRUE (witness y = True). The two orderings are equivalent "
        "here BECAUSE the body Q doesn't depend on x. When the body DOES "
        "depend on x (as in level 0's P(x, y) = x ↔ y), the orderings can "
        "diverge — that's when quantifier-order alternation matters."
    )
    return _pack(
        instruction, thought, response,
        {
            "kind": "nested_quantifier",
            "outer_q": "forall",
            "outer_var": "x",
            "inner_q": "exists",
            "inner_var": "y",
            "body": "y",  # doesn't depend on x
            "claim": True,  # ∀x∃y y is true (y=True works)
        },
    )
