"""Boundary cases for the standard K, T, S4, and S5 hierarchy.

The existing necessity family presents one positive canonical axiom per system.
This family instead asks which strengthening is *not* licensed at each boundary.
Every verdict is independently replayed through ``modal_axiom_valid``.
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


def family_modal_system_distinction(idx, complexity=0):
    """Return one deterministic hierarchy-boundary classification."""
    del idx
    complexity = max(0, min(int(complexity), 3))
    return (_level0, _level1, _level2, _level3)[complexity]()


def _level0():
    return _pack(
        (
            "Does the basic normal modal system K validate axiom T, box P -> P? "
            "Answer VALID or INVALID and name the missing frame condition."
        ),
        (
            "Axiom T (□P → P) corresponds to reflexive accessibility. K places "
            "no reflexivity requirement on its frames, so a world may fail to "
            "access itself. Assign P at every world it does access but make P "
            "false at that world; then □P holds and P does not. The modal-logic "
            "boundary from K to T is therefore substantive."
        ),
        (
            "{verdict} -- K does not validate axiom T; adding reflexivity is "
            "exactly the step from K to system T."
        ),
        axiom="T",
        system="K",
    )


def _level1():
    return _pack(
        (
            "Does modal system S4 validate axiom T, box P -> P? Answer VALID "
            "or INVALID and account for inheritance in the system hierarchy."
        ),
        (
            "S4 extends T by adding axiom 4, so S4 frames remain reflexive while "
            "also becoming transitive. Because axiom T (□P → P) is already "
            "valid on every reflexive frame, the additional transitivity cannot "
            "remove it. Modal-logic validity is inherited by this stronger "
            "normal system."
        ),
        (
            "{verdict} -- S4 inherits axiom T because S4 is the reflexive, "
            "transitive extension of T."
        ),
        axiom="T",
        system="S4",
    )


def _level2():
    return _pack(
        (
            "Does modal system T validate axiom 4, box P -> box box P? Answer "
            "VALID or INVALID and identify what separates T from S4."
        ),
        (
            "Axiom 4 (□P → □□P) requires transitive accessibility. T requires "
            "only reflexivity, so a T-frame may contain w reaching v and v "
            "reaching u without w reaching u. A valuation can make P necessary "
            "at w while failing to make P necessary at v. Thus the modal-logic "
            "step from T to S4 adds a real transitivity condition."
        ),
        (
            "{verdict} -- T alone does not validate axiom 4; transitivity is "
            "the additional condition supplied by S4."
        ),
        axiom="4",
        system="T",
    )


def _level3():
    return _pack(
        (
            "Does modal system S4 validate axiom 5, diamond P -> box diamond P? "
            "Answer VALID or INVALID and identify what separates S4 from S5."
        ),
        (
            "Axiom 5 (◇P → □◇P) requires Euclidean accessibility. S4 frames are "
            "reflexive and transitive but need not be Euclidean: two worlds "
            "reachable from a common source need not share access to the same "
            "possibility witness. Therefore possibility at the source need not "
            "be necessary possibility there. This is the modal-logic boundary "
            "between S4 and S5."
        ),
        (
            "{verdict} -- S4 does not validate axiom 5; the Euclidean condition "
            "that licenses necessary possibility belongs to S5."
        ),
        axiom="5",
        system="S4",
    )
