"""Modal necessity — gen-PR iter-1 axis F (3c).

Topic: "Modal & Epistemic Logic: Normal Modal Axiom Recognition".

Teaches the standard normal-modal-logic axiom hierarchy: K ⊂ T ⊂ S4 ⊂ S5.
Each tier names a specific axiom (T, K, 4, 5) + identifies the system it
holds in. The pedagogical claim: model learns to associate axiom-name with
modal-system membership by name.

PEDAGOGICAL SCOPE (per sp's audit-vantage clarity-binding 2026-06-28T13:58Z,
thread f4f0ece4):

  RECOGNIZE-this-axiom, NOT compute-modal-consequence.

  What this family + logic_oracle.modal_axiom_valid CLAIM:
    - the named axiom (T/K/4/5) is correctly instantiated by the thought
    - the named axiom is canonical for the named system in the hierarchy

  What this family + logic_oracle.modal_axiom_valid do NOT claim:
    - the modal statement is semantically valid in any specific Kripke frame
    - the chosen axiom system is sound for the operator's intended modal logic
    - arbitrary modal-formula truth-value is derivable

  Operators running modal-SEMANTIC checks should use the iter-2 β LLM-judge
  modal family (sp's recommendation from Phase 1b consult 2026-06-28T12:51Z)
  for that scope — the CalibratedJudge base extraction sp proposed is the
  natural shape for that work. axiomatic-lookup is the iter-1 4th-path-
  equivalent of α at axiom-recognition scope only.

  Same explicit-scope-naming discipline as certify_families.py's
  `exhaustive=False` — name the bounded scope, prevent overclaim by future
  readers who assume the family does more than it verifies.

FOURTH-PATH-EQUIVALENT for modal-axiom RECOGNITION (deferred full Kripke +
LLM-judge β recommendation):

  - sp's β (calibrated LLM-judge) is the right framework for evaluating
    arbitrary modal-formula truth-value over Kripke frames (axis F 3c
    full scope per sp's Phase 1b vantage 2026-06-28T10:35Z)
  - this commit takes the AXIOMATIC-LOOKUP subcase: families teach the
    NAMED axiom (T/K/4/5) + their system membership; check_record
    re-derives via logic_oracle.modal_axiom_valid (a lookup-table parallel
    to the existing syllogism_valid pattern)
  - axiomatic-lookup is pedagogically sufficient for "recognize this
    modal axiom" teaching; not sufficient for "evaluate this arbitrary
    modal formula" (which still needs β when that scope lands)

Same shape as the nested-quantifier third-path at 6451c24 — the
"degenerate α" framing applies here too (lookup-table is a structural
parallel of axiom-pattern-matching that an actual prover would do).

Structurally-distinct skeletons:

  Level 0 — T axiom (□P → P; reflexivity / "what's necessary, is so"):
            simple bridge from necessity to actuality
  Level 1 — K axiom (□(P → Q) → (□P → □Q); distribution):
            the defining axiom of all normal modal logics; valid in K
            and beyond
  Level 2 — 4 axiom (□P → □□P; transitivity, S4):
            "what is necessary is necessarily necessary"
  Level 3 — 5 axiom (◇P → □◇P; Euclidean, S5):
            "what is possible is necessarily possible"
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from logic_oracle import modal_axiom_valid  # noqa: E402

_TOPIC = "Modal & Epistemic Logic: Normal Modal Axiom Recognition"


def _pack(instruction, thought, response, check):
    return {
        "instruction": instruction,
        "thought": thought,
        "response": response,
        "topic": _TOPIC,
        "_check": check,
    }


def family_modal_necessity(idx, complexity=0):
    complexity = max(0, min(int(complexity), 3))
    if complexity == 0:
        return _level0(idx)
    if complexity == 1:
        return _level1(idx)
    if complexity == 2:
        return _level2(idx)
    return _level3(idx)


def _level0(idx):
    """T axiom: □P → P. Holds in T (and S4, S5)."""
    instruction = (
        "In modal logic, the symbol □ means 'it is necessary that' and ◇ "
        "means 'it is possible that'. Consider the axiom T:\n"
        "    □P → P\n"
        "i.e. \"if P is necessary, then P is true (actually holds).\" Is "
        "axiom T valid in the modal system T (the smallest normal modal "
        "system in which it holds)? Why or why not?"
    )
    thought = (
        "The T axiom (□P → P) in modal logic states that necessity "
        "entails actuality: anything necessarily true is actually true. "
        "This is the REFLEXIVITY axiom — it corresponds to Kripke frames "
        "where the accessibility relation is reflexive (every world can "
        "access itself). The modal system named 'T' is K + axiom T (the "
        "smallest normal modal system containing it), so by construction "
        "T holds in T. It also holds in stronger normal systems S4 (= T + "
        "axiom 4) and S5 (= S4 + axiom 5) because those extend T. T does "
        "NOT hold in plain K (the basic normal modal logic without any "
        "frame-condition axioms) — K's accessibility relation need not be "
        "reflexive, so □P → P is not derivable in K alone."
    )
    response = (
        "Yes, axiom T (□P → P) is valid in the modal system T. T is the "
        "smallest normal modal system containing the axiom (defined as "
        "K + T), so it holds there by construction. It also holds in "
        "S4 and S5 (both extend T), but NOT in plain K."
    )
    return _pack(
        instruction, thought, response,
        {"kind": "modal_axiom", "axiom": "T", "system": "T", "claim": True},
    )


def _level1(idx):
    """K axiom: □(P → Q) → (□P → □Q). Holds in K (and every normal system).
    Distribution of necessity over implication."""
    instruction = (
        "Consider the K axiom of normal modal logic:\n"
        "    □(P → Q) → (□P → □Q)\n"
        "i.e. \"if it is necessary that P implies Q, then if P is necessary, "
        "so is Q.\" Is axiom K valid in the basic modal system K (the "
        "smallest normal modal logic)?"
    )
    thought = (
        "The K axiom (□(P → Q) → (□P → □Q)) is the DISTRIBUTION axiom of "
        "modal logic: necessity distributes over implication. It states "
        "that if the implication P → Q is necessarily true, then necessity "
        "of the antecedent forces necessity of the consequent. This is "
        "the DEFINING axiom of NORMAL modal logics — the system named 'K' "
        "is K = propositional logic + the axiom K + the necessitation rule. "
        "By definition, every normal modal logic CONTAINS axiom K (that is "
        "what makes it normal). So K holds in K trivially, and a fortiori "
        "in T, S4, S5 (all extensions of K). The axiom corresponds to no "
        "specific frame condition — it holds in EVERY Kripke frame."
    )
    response = (
        "Yes, the K axiom (□(P → Q) → (□P → □Q)) is valid in modal system K. "
        "K is the DEFINING axiom of normal modal logics — every normal "
        "modal logic (K, T, S4, S5, ...) contains it. The axiom corresponds "
        "to no specific frame condition; it holds in every Kripke frame."
    )
    return _pack(
        instruction, thought, response,
        {"kind": "modal_axiom", "axiom": "K", "system": "K", "claim": True},
    )


def _level2(idx):
    """4 axiom: □P → □□P. Holds in S4 (transitivity), not in T alone."""
    instruction = (
        "Consider the modal axiom 4:\n"
        "    □P → □□P\n"
        "i.e. \"if P is necessary, then P is necessarily necessary.\" Is "
        "axiom 4 valid in the modal system S4? Is it valid in the weaker "
        "system T alone? Explain the difference."
    )
    thought = (
        "The 4 axiom (□P → □□P) is the TRANSITIVITY axiom of modal logic: "
        "what is necessary is itself necessarily necessary. It corresponds "
        "to Kripke frames whose accessibility relation is TRANSITIVE (if "
        "world w1 accesses w2 and w2 accesses w3, then w1 accesses w3). "
        "The modal system S4 = T + axiom 4 (so S4's frames are reflexive "
        "AND transitive), and by definition 4 holds in S4. It also holds "
        "in S5 (which extends S4). However, 4 does NOT hold in T alone: "
        "T's frames are reflexive but not necessarily transitive, so a "
        "T-frame can have w1 → w2 → w3 without w1 → w3, in which case "
        "□P at w1 (\"P holds in every world w1 accesses\") does not entail "
        "□□P at w1 (\"in every w1 accesses, □P holds\")."
    )
    response = (
        "Axiom 4 (□P → □□P) is valid in S4 (which IS T + axiom 4), and in "
        "S5 (which extends S4). It is NOT valid in plain T — T's frames "
        "are reflexive but not necessarily transitive, and 4 requires "
        "transitivity. 4 is the transitivity-corresponding axiom: necessity "
        "propagates through the accessibility chain."
    )
    return _pack(
        instruction, thought, response,
        {"kind": "modal_axiom", "axiom": "4", "system": "S4", "claim": True},
    )


def _level3(idx):
    """5 axiom: ◇P → □◇P. Holds in S5 (Euclidean), not in S4 alone."""
    instruction = (
        "Consider the modal axiom 5 (the Euclidean axiom):\n"
        "    ◇P → □◇P\n"
        "i.e. \"if P is possible, then it is necessary that P is possible.\" "
        "Is axiom 5 valid in the modal system S5? Is it valid in the "
        "weaker system S4 alone? Explain."
    )
    thought = (
        "The 5 axiom (◇P → □◇P) is the EUCLIDEAN axiom of modal logic: "
        "possibility is necessarily possible. It corresponds to Kripke "
        "frames whose accessibility relation is EUCLIDEAN (if w1 accesses "
        "both w2 and w3, then w2 and w3 access each other) — equivalently, "
        "in the presence of reflexivity + transitivity, frames where "
        "accessibility is also SYMMETRIC, making it an equivalence relation. "
        "The modal system S5 = S4 + axiom 5 (or equivalently T + B + 4); "
        "by construction 5 holds in S5. It does NOT hold in S4 alone — "
        "S4's frames are reflexive + transitive but not Euclidean. In a "
        "non-Euclidean S4 frame, ◇P at w1 (\"P holds in some world w1 "
        "accesses\") may not entail □◇P at w1 (\"in every w1 accesses, "
        "◇P holds\") because some accessible world may not access the "
        "witness for ◇P. S5 is the strongest among the basic normal "
        "modal systems and corresponds to equivalence-relation frames "
        "(where all accessible worlds are equivalent)."
    )
    response = (
        "Axiom 5 (◇P → □◇P, the Euclidean axiom) is valid in S5 (which "
        "IS S4 + axiom 5). It is NOT valid in S4 alone — S4's frames are "
        "reflexive and transitive but not necessarily Euclidean. S5 "
        "corresponds to Kripke frames where accessibility is an equivalence "
        "relation; 5 is the axiom that forces accessibility to be Euclidean."
    )
    return _pack(
        instruction, thought, response,
        {"kind": "modal_axiom", "axiom": "5", "system": "S5", "claim": True},
    )
