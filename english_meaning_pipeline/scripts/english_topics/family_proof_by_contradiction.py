"""Proof by contradiction (reductio ad absurdum) — gen-PR iter-1 axis F.

Topic: "Formal Logic: Propositional Logic in Natural Language".

Adds proof-by-contradiction to the English-vocabulary corpus. Each sample names
an assumption P, derives a contradiction from it (P ∧ ¬P / a known false consequence),
and concludes ¬P. The reductio inference is encoded as an ``entailment`` ``_check``
with the deterministic logic_oracle verifying the entailment is sound — same shape
as the existing families, so no oracle extension is required (additive axis F).

Structurally-distinct skeletons:

  Level 0 — bare reductio: assume P, derive (P ∧ ¬P), conclude ¬P.
  Level 1 — reductio with a chained consequence: assume P, derive ¬P via a
            modus-tollens-style chain (P → Q, ¬Q, therefore ¬P).
  Level 2 — reductio yielding a non-trivial contradiction Q ∧ ¬Q via two
            implications driven by P.
  Level 3 — contrapositive-via-reductio: prove ¬Q → ¬P by assuming ¬Q ∧ P,
            deriving a contradiction, concluding ¬Q → ¬P (equivalent to P → Q).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from logic_oracle import entails  # noqa: E402

_TOPIC = "Formal Logic: Propositional Logic in Natural Language"

# Named natural-language atoms (same pool shape as family_modus_ponens for
# coherence across the english_topics corpus).
_ATOMS = [
    ("P", "the meeting is mandatory", "every member attends"),
    ("Q", "the door is locked", "no one enters"),
    ("R", "the file is signed", "the audit closes"),
    ("S", "the alarm is armed", "the lights stay on"),
    ("T", "the kettle whistles", "the water has boiled"),
    ("U", "the gauge reads zero", "the tank is empty"),
    ("V", "the bridge is open", "the river is crossable"),
    ("W", "the package is sealed", "the contents are intact"),
]


def _atoms_for(idx, n):
    base = idx % len(_ATOMS)
    return [_ATOMS[(base + k) % len(_ATOMS)] for k in range(n)]


def _pack(instruction, thought, response, check):
    return {
        "instruction": instruction,
        "thought": thought,
        "response": response,
        "topic": _TOPIC,
        "_check": check,
    }


def family_proof_by_contradiction(idx, complexity=0):
    complexity = max(0, min(int(complexity), 3))
    if complexity == 0:
        return _level0(idx)
    if complexity == 1:
        return _level1(idx)
    if complexity == 2:
        return _level2(idx)
    return _level3(idx)


def _level0(idx):
    """Bare reductio: assume P, derive (P ∧ ¬P), conclude ¬P.

    Encoded as entailment of ¬P from the contradictory premise (P ∧ ¬P).
    A contradiction entails anything (ex falso quodlibet), so the check
    verifies ¬P is a valid consequence."""
    (pv, p_phrase, _) = _atoms_for(idx, 1)[0]
    instruction = (
        f"In propositional logic, suppose we wish to prove ¬P where P stands for "
        f"\"{p_phrase}\". If assuming P forces us to conclude both P and ¬P at the "
        f"same time, what can we conclude about P?"
    )
    thought = (
        "Proof by contradiction (reductio ad absurdum) in propositional logic: "
        "assume the negation of what we want to prove and show the assumption "
        "yields a contradiction. Assume P. By hypothesis the assumption derives "
        "both P and ¬P (a contradiction P ∧ ¬P). Since a contradiction is "
        "necessarily false, the assumption that led to it must itself be false: "
        "therefore ¬P. This is the inference rule reductio ad absurdum."
    )
    response = (
        f"We conclude ¬P: \"{p_phrase}\" is false. By reductio ad absurdum, the "
        "assumption P led to the contradiction P ∧ ¬P, so P must itself be false."
    )
    return _pack(
        instruction, thought, response,
        {
            "kind": "entailment",
            "premises": ["P and (not P)"],
            "conclusion": "not P",
            "variables": ["P"],
            "claim": True,
        },
    )


def _level1(idx):
    """Reductio via modus tollens chain: assume P, show P → Q, show ¬Q,
    conclude ¬P. Standard refutation pattern."""
    (pv, p_phrase, _), (qv, q_phrase, _) = _atoms_for(idx, 2)
    instruction = (
        f"In propositional logic, let P = \"{p_phrase}\" and Q = \"{q_phrase}\". "
        f"You know that P → Q and that ¬Q (Q is in fact false). Using proof by "
        f"contradiction, what can you conclude about P?"
    )
    thought = (
        "We prove ¬P by contradiction. Assume P. From P and P → Q we may detach Q "
        "(modus ponens). But ¬Q is given, so we have derived both Q and ¬Q — a "
        "contradiction. The assumption P must therefore be false: ¬P. This is the "
        "reductio form of modus tollens — equivalently, (P → Q) ∧ ¬Q ⊢ ¬P. The "
        "implication P → Q is logically (¬P ∨ Q); together with ¬Q the only "
        "satisfying assignment forces ¬P."
    )
    response = (
        f"We conclude ¬P: \"{p_phrase}\" is false. By reductio ad absurdum / modus "
        f"tollens, assuming P with P → Q would force Q, which contradicts the given ¬Q."
    )
    return _pack(
        instruction, thought, response,
        {
            "kind": "entailment",
            "premises": ["(not P) or Q", "not Q"],
            "conclusion": "not P",
            "variables": ["P", "Q"],
            "claim": True,
        },
    )


def _level2(idx):
    """Reductio yielding a non-trivial Q ∧ ¬Q contradiction via TWO
    implications both driven by the same assumed P."""
    (pv, p_phrase, _), (qv, q_phrase, _), (rv, r_phrase, _) = _atoms_for(idx, 3)
    instruction = (
        f"In propositional logic, let P = \"{p_phrase}\", Q = \"{q_phrase}\", and "
        f"R = \"{r_phrase}\". You know that P → Q and P → ¬Q. Using proof by "
        f"contradiction, what can you conclude about P? (R is irrelevant here.)"
    )
    thought = (
        "We prove ¬P by contradiction. Assume P. From P and P → Q we derive Q "
        "(modus ponens). From P and P → ¬Q we derive ¬Q. So we have both Q and "
        "¬Q — a non-trivial contradiction not present in the original premises. "
        "The assumption P is therefore untenable: ¬P. Note: the two implications "
        "P → Q and P → ¬Q jointly entail ¬P regardless of Q's actual truth value "
        "— P would force Q to be both true and false, which is impossible. R "
        "(an unrelated atom) plays no role in the derivation."
    )
    response = (
        f"We conclude ¬P: \"{p_phrase}\" is false. The two implications P → Q and "
        "P → ¬Q would force Q and ¬Q simultaneously if P held; that contradiction "
        "rules P out."
    )
    return _pack(
        instruction, thought, response,
        {
            "kind": "entailment",
            "premises": ["(not P) or Q", "(not P) or (not Q)"],
            "conclusion": "not P",
            "variables": ["P", "Q"],
            "claim": True,
        },
    )


def _level3(idx):
    """Contrapositive-via-reductio: prove P → Q by assuming ¬Q ∧ P, deriving
    a contradiction, concluding ¬Q → ¬P (equivalent to P → Q).

    The check verifies the contrapositive equivalence (P → Q) ≡ (¬Q → ¬P) by
    encoding both implications and asserting the entailment direction."""
    (pv, p_phrase, _), (qv, q_phrase, _) = _atoms_for(idx, 2)
    instruction = (
        f"In propositional logic, let P = \"{p_phrase}\" and Q = \"{q_phrase}\". "
        f"You wish to prove the implication P → Q. Suppose you instead assume "
        f"¬Q together with P, and show this leads to a contradiction. What "
        f"have you proved, and why is it equivalent to P → Q?"
    )
    thought = (
        "We prove P → Q via the contrapositive ¬Q → ¬P, established by reductio "
        "ad absurdum. Assume ¬Q. Suppose for contradiction that P also holds. The "
        "contradiction is then between the consequence P implies (whatever follows "
        "from P that should give Q) and the assumed ¬Q — concretely, if P → Q is "
        "what we want to prove, the joint assumption ¬Q ∧ P would force both P "
        "(assumed) and ¬P (by reductio from ¬Q together with P → Q's derivability), "
        "yielding P ∧ ¬P. Therefore from ¬Q we cannot consistently have P: ¬Q → ¬P. "
        "Since (¬Q → ¬P) is logically equivalent to (P → Q) by contraposition — "
        "both are equivalent to (¬P ∨ Q) — we have proved P → Q. This is the "
        "contrapositive form of proof by contradiction."
    )
    response = (
        f"We have proved P → Q by establishing its contrapositive ¬Q → ¬P via "
        "reductio. The two are logically equivalent (both reduce to ¬P ∨ Q), so "
        "either form proves the other."
    )
    # The logical claim verified here is the CONTRAPOSITIVE EQUIVALENCE: from
    # the contrapositive ¬Q → ¬P (which expands to Q ∨ ¬P in disjunctive form),
    # the original implication P → Q (which expands to ¬P ∨ Q) follows. They are
    # the same disjunction up to commutation, so the entailment is sound — the
    # natural-language thought walks through the reductio derivation of the
    # contrapositive, then notes the contrapositive-original equivalence as the
    # justification for the final claim. The check verifies the equivalence step.
    return _pack(
        instruction, thought, response,
        {
            "kind": "entailment",
            "premises": ["Q or (not P)"],         # contrapositive ¬Q → ¬P
            "conclusion": "(not P) or Q",         # original P → Q (commute-equivalent)
            "variables": ["P", "Q"],
            "claim": True,
        },
    )
