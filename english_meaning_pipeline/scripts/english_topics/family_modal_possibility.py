"""Possibility conditions in normal modal systems.

This family complements ``family_modal_necessity`` with two axioms whose
consequents use possibility directly:

* D: ``box P -> diamond P`` distinguishes arbitrary from serial frames.
* B: ``P -> box diamond P`` distinguishes reflexive from symmetric frames.

Each tier asks about a different axiom/system pair and derives its answer from
``logic_oracle.modal_axiom_valid``. The family remains an axiom-recognition
exercise; it does not claim to decide arbitrary modal formulas.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from logic_oracle import modal_axiom_valid  # noqa: E402


_TOPIC = "Modal & Epistemic Logic: Normal Modal Axiom Recognition"


def _pack(instruction, thought, response, *, axiom, system):
    result = modal_axiom_valid(axiom, system)
    return {
        "instruction": instruction,
        "thought": thought,
        "response": response.format(verdict="VALID" if result else "INVALID"),
        "topic": _TOPIC,
        "_check": {
            "kind": "modal_axiom",
            "axiom": axiom,
            "system": system,
            "claim": result,
        },
    }


def family_modal_possibility(idx, complexity=0):
    """Return one of four deterministic D/B possibility distinctions."""
    del idx
    complexity = max(0, min(int(complexity), 3))
    return (_level0, _level1, _level2, _level3)[complexity]()


def _level0():
    return _pack(
        (
            "In normal modal logic, axiom D is box P -> diamond P: if P is "
            "necessary, P must be possible. Is D valid in the basic system K? "
            "Answer VALID or INVALID and identify the relevant frame condition."
        ),
        (
            "Axiom D (□P → ◇P) requires serial accessibility: every world must "
            "reach at least one world. System K permits a dead-end world. At "
            "such a world □P is vacuously true while ◇P is false, so K does not "
            "validate D. This is a modal-logic counterframe, not a claim about "
            "one chosen valuation."
        ),
        (
            "{verdict} -- D is not guaranteed in K because K frames need not be "
            "serial; a dead-end world refutes box P -> diamond P."
        ),
        axiom="D",
        system="K",
    )


def _level1():
    return _pack(
        (
            "Axiom D says box P -> diamond P. Is D valid in modal system T? "
            "Answer VALID or INVALID and explain why T changes the K result."
        ),
        (
            "In propositional logic with modal operators, system T requires reflexive "
            "accessibility. Reflexivity makes every "
            "world access itself, and therefore makes the frame serial. If □P "
            "holds at a T-world, P holds at every accessible world, including "
            "the world itself; that same accessible world witnesses ◇P. Hence "
            "the modal-logic axiom D holds in T."
        ),
        (
            "{verdict} -- T's reflexivity guarantees an accessible witness, so "
            "box P entails diamond P."
        ),
        axiom="D",
        system="T",
    )


def _level2():
    return _pack(
        (
            "The modal axiom B is P -> box diamond P: if P is actual, then it "
            "is necessary that P remain possible. Is B valid in system T? "
            "Answer VALID or INVALID and distinguish reflexivity from symmetry."
        ),
        (
            "Axiom B (P → □◇P) requires symmetric accessibility. System T only "
            "requires reflexivity. In a reflexive frame, w may reach v without "
            "v reaching back to w. Let P hold only at w: P is true at w, but at "
            "v there is no accessible P-world, so ◇P fails there and □◇P fails "
            "at w. Thus reflexivity alone does not validate B in modal logic."
        ),
        (
            "{verdict} -- B is not valid in T because reflexivity does not force "
            "the symmetric return path needed to preserve possibility."
        ),
        axiom="B",
        system="T",
    )


def _level3():
    return _pack(
        (
            "Axiom B is P -> box diamond P. Is B valid in modal system S5? "
            "Answer VALID or INVALID and relate the result to S5 accessibility."
        ),
        (
            "In propositional logic with modal operators, S5 accessibility is an equivalence "
            "relation, so it is symmetric. "
            "If P holds at w and w reaches v, symmetry gives a return edge from "
            "v to w. The P-world w therefore witnesses ◇P at every world v "
            "accessible from w, which makes □◇P true at w. The modal-logic "
            "axiom B is consequently valid in S5."
        ),
        (
            "{verdict} -- S5 validates B because symmetric accessibility lets "
            "every reachable world return to the actual P-world."
        ),
        axiom="B",
        system="S5",
    )
