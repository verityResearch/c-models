"""Modus Ponens -- COMPLEXITY-TIERED (0..3) English formal-logic family.

Topic: "Formal Logic: Propositional Logic in Natural Language".

Each sample frames a modus-ponens style inference in natural language with named
atoms (e.g. "It is raining" for P). The conclusion is a PROVABLE TRUTH: the
underlying entailment is re-derived by the deterministic ``logic_oracle`` and
embedded in an ``entailment`` ``_check`` record, so the triplet is verified
(not merely judged) before any LLM judge runs. The ``thought`` trace cites
propositional logic / modus ponens / formal connectives so it passes the
deterministic ``verify_thought(require_citation=True)`` gate.

Structurally-distinct skeletons (progressively richer derivations):

  Level 0 -- bare modus ponens: from P and (P -> Q) conclude Q (one step).
  Level 1 -- modus ponens with an irrelevant extra premise + an explicit
             contrast against the affirming-the-consequent FALLACY (the form
             we DON'T use), still a single valid detachment.
  Level 2 -- two-step chain: P, (P -> Q), (Q -> R) conclude R (modus ponens
             applied twice / hypothetical syllogism then detachment).
  Level 3 -- four-link chain: P, (P -> Q), (Q -> R), (R -> S) conclude S
             (multi-step derivation, threaded through every link).
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from logic_oracle import entails  # noqa: E402

_TOPIC = "Formal Logic: Propositional Logic in Natural Language"

# Named natural-language atoms keyed to single-letter propositional variables.
# A pool of self-contained "if A then B" English sentences used to dress the
# abstract atoms so the framing is natural language, not bare symbols.
_ATOMS = [
    ("P", "it is raining", "the ground gets wet"),
    ("Q", "the streets are slippery", "drivers slow down"),
    ("R", "traffic is light", "the commute is short"),
    ("S", "Mara arrives early", "the meeting starts on time"),
    ("T", "the alarm is set", "she wakes at six"),
    ("U", "the battery is charged", "the phone turns on"),
    ("V", "the gate is open", "the dog runs out"),
    ("W", "the kettle boils", "steam rises"),
]


def _atoms_for(idx, n):
    """Deterministically pick ``n`` distinct atom tuples for this idx."""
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


def family_modus_ponens(idx, complexity=0):
    complexity = max(0, min(int(complexity), 3))
    if complexity == 0:
        return _level0(idx)
    if complexity == 1:
        return _level1(idx)
    if complexity == 2:
        return _level2(idx)
    return _level3(idx)


def _level0(idx):
    """Bare modus ponens: P, (P -> Q) therefore Q."""
    (pv, p_phrase, _), (qv, q_phrase, _) = _atoms_for(idx, 2)
    instruction = (
        f"In propositional logic, suppose P stands for \"{p_phrase}\" and Q stands "
        f"for \"{q_phrase}\". You are told that P is true and that P implies Q "
        f"(P → Q). Using natural-language reasoning, what can you conclude about Q?"
    )
    thought = (
        "This is the inference rule modus ponens of propositional logic: from the "
        "two premises P and the conditional P → Q, we may detach the consequent and "
        "conclude Q. The conditional P → Q is equivalent to (¬P ∨ Q); together with "
        "the assertion that P holds, the only way to satisfy both premises forces Q "
        f"to be true. Hence \"{q_phrase}\" must hold."
    )
    response = (
        f"We can conclude Q: \"{q_phrase}\" is true. By modus ponens, P together with "
        f"P → Q entails Q."
    )
    return _pack(
        instruction,
        thought,
        response,
        {
            "kind": "entailment",
            "premises": ["P", "(not P) or Q"],
            "conclusion": "Q",
            "variables": ["P", "Q"],
            "claim": True,
        },
    )


def _level1(idx):
    """Modus ponens with an irrelevant extra premise, contrasted against the
    affirming-the-consequent fallacy."""
    (pv, p_phrase, _), (qv, q_phrase, _), (rv, r_phrase, _) = _atoms_for(idx, 3)
    instruction = (
        f"In propositional logic, let P = \"{p_phrase}\", Q = \"{q_phrase}\", and "
        f"R = \"{r_phrase}\". You know that P → Q, that P is true, and (irrelevantly) "
        f"that R is true. Can you validly conclude Q? Could you instead conclude P "
        f"merely from Q being true?"
    )
    thought = (
        "By modus ponens in propositional logic, the premises P and P → Q (i.e. "
        "¬P ∨ Q) detach to give Q; the extra premise R is logically inert and does "
        "not affect the derivation. Note the contrast: concluding P from Q together "
        "with P → Q would be the fallacy of affirming the consequent, which is "
        "INVALID because P → Q permits a model where Q is true while P is false. So "
        f"Q follows soundly, but the converse inference to \"{p_phrase}\" does not."
    )
    response = (
        f"Yes — Q (\"{q_phrase}\") follows by modus ponens from P and P → Q; R is "
        f"irrelevant. No — inferring P from Q would be affirming the consequent, an "
        f"invalid form."
    )
    return _pack(
        instruction,
        thought,
        response,
        {
            "kind": "entailment",
            "premises": ["P", "(not P) or Q", "R"],
            "conclusion": "Q",
            "variables": ["P", "Q", "R"],
            "claim": True,
        },
    )


def _level2(idx):
    """Two-step chain: P, (P -> Q), (Q -> R) therefore R."""
    (pv, p_phrase, _), (qv, q_phrase, _), (rv, r_phrase, _) = _atoms_for(idx, 3)
    instruction = (
        f"In propositional logic, let P = \"{p_phrase}\", Q = \"{q_phrase}\", and "
        f"R = \"{r_phrase}\". Given that P is true, that P → Q, and that Q → R, work "
        f"through the chain and state what follows about R."
    )
    thought = (
        "We apply modus ponens twice in propositional logic. Step 1: from P and "
        "P → Q (¬P ∨ Q), detach Q. Step 2: now that Q holds, combine it with the "
        "second conditional Q → R (¬Q ∨ R) and detach R. Equivalently, P → Q and "
        "Q → R chain by hypothetical syllogism to P → R, and modus ponens on P then "
        f"yields R. Therefore \"{r_phrase}\" must be true."
    )
    response = (
        f"R follows: \"{r_phrase}\" is true. Modus ponens on P and P → Q gives Q, "
        f"then modus ponens on Q and Q → R gives R."
    )
    return _pack(
        instruction,
        thought,
        response,
        {
            "kind": "entailment",
            "premises": ["P", "(not P) or Q", "(not Q) or R"],
            "conclusion": "R",
            "variables": ["P", "Q", "R"],
            "claim": True,
        },
    )


def _level3(idx):
    """Four-link chain: P, (P -> Q), (Q -> R), (R -> S) therefore S."""
    (pv, p_phrase, _), (qv, q_phrase, _), (rv, r_phrase, _), (sv, s_phrase, _) = \
        _atoms_for(idx, 4)
    instruction = (
        f"In propositional logic, let P = \"{p_phrase}\", Q = \"{q_phrase}\", "
        f"R = \"{r_phrase}\", and S = \"{s_phrase}\". You are given P, and the chain "
        f"of conditionals P → Q, Q → R, and R → S. Derive, link by link, what "
        f"follows about S."
    )
    thought = (
        "We thread modus ponens through a four-link chain in propositional logic. "
        "From P and P → Q detach Q; from Q and Q → R detach R; from R and R → S "
        "detach S. Equivalently the three conditionals compose by repeated "
        "hypothetical syllogism into P → S, and modus ponens on the asserted P "
        "detaches the final consequent. Each conditional P → Q is read as ¬P ∨ Q, so "
        f"every model satisfying all premises must make S true; hence \"{s_phrase}\"."
    )
    response = (
        f"S follows: \"{s_phrase}\" is true. Chaining modus ponens across "
        f"P → Q → R → S from the asserted P detaches Q, then R, then S."
    )
    return _pack(
        instruction,
        thought,
        response,
        {
            "kind": "entailment",
            "premises": ["P", "(not P) or Q", "(not Q) or R", "(not R) or S"],
            "conclusion": "S",
            "variables": ["P", "Q", "R", "S"],
            "claim": True,
        },
    )
