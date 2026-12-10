"""Contested premise — gen-PR iter-1 axis F.

Topic: "Formal Logic: Propositional Logic in Natural Language".

Distinguishes ARGUMENT VALIDITY (the inference is logically correct given the
premises) from ARGUMENT SOUNDNESS (the inference is valid AND the premises are
all true). Each sample presents a logically valid inference whose conclusion
depends on a premise the natural language explicitly flags as dubious or
contested. The model should affirm the validity of the inference while
recognizing the conclusion's epistemic status is contingent on the contested
premise's actual truth.

This pattern is missing from the current English-vocabulary corpus (existing
families teach only valid + uncontested forms; the model never sees the
validity/soundness distinction explicitly). Additive: no logic_oracle
extension needed — the _check verifies the underlying entailment is valid;
the contestedness lives in the natural-language framing.

Structurally-distinct skeletons:

  Level 0 — single contested premise feeding a single inference. Argument is
            valid; soundness contingent on the dubious premise.
  Level 1 — two premises, one stipulated true, one explicitly contested. Same
            inference shape; the contestedness is localized.
  Level 2 — chain (P → Q, Q → R, P) where one link is contested. Conclusion
            R depends on the contested link.
  Level 3 — head-to-head: same inference run twice with the same valid
            structure, one round with all premises stipulated true, the other
            with a contested premise. Shows soundness diverges while
            validity holds in both.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from logic_oracle import entails  # noqa: E402

_TOPIC = "Formal Logic: Propositional Logic in Natural Language"

_ATOMS = [
    ("P", "the witness was present at the scene",
     "they had direct knowledge of the events"),
    ("Q", "the suspect held the only key",
     "no one else could have entered the room"),
    ("R", "the experimental result is reproducible",
     "the hypothesis is well-supported"),
    ("S", "the historical document is authentic",
     "the recorded events occurred as described"),
    ("T", "the survey sample is representative",
     "the population inference is valid"),
    ("U", "the test is sensitive to all variants",
     "a negative result rules out infection"),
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


def family_contested_premise(idx, complexity=0):
    complexity = max(0, min(int(complexity), 3))
    if complexity == 0:
        return _level0(idx)
    if complexity == 1:
        return _level1(idx)
    if complexity == 2:
        return _level2(idx)
    return _level3(idx)


def _level0(idx):
    """Single contested premise feeding a single modus-ponens inference."""
    (pv, p_phrase, q_phrase) = _atoms_for(idx, 1)[0]
    instruction = (
        f"Consider this argument in propositional logic. Premise 1: \"{p_phrase}\". "
        f"Premise 2: If \"{p_phrase}\", then \"{q_phrase}\" (P → Q). Conclusion: "
        f"\"{q_phrase}\" (Q). Premise 2 is stipulated true for this exercise, "
        f"while Premise 1 is contested — there is "
        f"reasonable doubt about whether \"{p_phrase}\" actually holds. Is the "
        f"argument VALID? Is the argument SOUND? Distinguish the two."
    )
    thought = (
        "We separate validity from soundness in propositional logic. The argument "
        "form is modus ponens: from P and P → Q we may detach Q. The inference is "
        "VALID — the form is truth-preserving, so if BOTH premises are true the "
        "conclusion must be true (this is a property of the form, independent of "
        "the premises' actual truth). However, the argument's SOUNDNESS additionally "
        "requires that every premise IS in fact true. Premise 2 is stipulated "
        "true here; Premise 1 is contested, so its "
        "actual truth value is in doubt. Therefore the argument is VALID but its "
        "SOUNDNESS is contingent on the contested premise's actual truth: we cannot "
        "affirm the conclusion with certainty without first settling the contested "
        "premise."
    )
    response = (
        "The argument is VALID (the form, modus ponens, is truth-preserving) but its "
        "SOUNDNESS is uncertain. Validity holds regardless of premise truth; soundness "
        "additionally requires all premises to be actually true. Premise 1 being "
        "contested means the conclusion follows IF the premise holds, but its actual "
        "truth status depends on resolving the contested premise."
    )
    return _pack(
        instruction, thought, response,
        {  # entailment check: the inference itself is valid (modus ponens)
            "kind": "entailment",
            "premises": ["P", "(not P) or Q"],
            "conclusion": "Q",
            "variables": ["P", "Q"],
            "claim": True,
        },
    )


def _level1(idx):
    """Two premises (one uncontested, one contested); inference form unchanged.
    Locates the contestedness — the operator can see WHICH premise to scrutinize."""
    (pv, p_phrase, _), (qv, q_phrase, r_phrase) = _atoms_for(idx, 2)
    instruction = (
        f"Consider this argument. Premise 1 (stipulated true): \"{p_phrase}\". "
        f"Premise 2 (contested — there is doubt about its truth): if "
        f"\"{p_phrase}\" then \"{r_phrase}\". Conclusion: \"{r_phrase}\". "
        f"Is the inference valid? Is the argument sound? Which premise's status "
        f"determines soundness?"
    )
    thought = (
        "The inference is modus ponens (P, P → R ⊢ R) — VALID, by the truth-"
        "preserving form. For SOUNDNESS, every premise must be actually true. "
        "Premise 1 is explicitly stipulated true. Premise 2 (the "
        "implication P → R) is contested — its actual truth is in doubt. "
        "Therefore the argument's soundness hinges on premise 2's status: if "
        "the implication actually holds, the argument is sound and the "
        "conclusion follows; if the implication does not actually hold, the "
        "argument is valid-but-unsound and the conclusion does not get "
        "epistemic support. The validity/soundness distinction localizes the "
        "scrutiny — we need to resolve premise 2, not the inference."
    )
    response = (
        "The argument is VALID (modus ponens). SOUNDNESS depends on premise 2 "
        "(the contested implication). If premise 2 holds, the conclusion is "
        "supported; if not, the argument is valid-but-unsound. The validity/"
        "soundness distinction tells us WHICH part to scrutinize: not the "
        "inference, but the contested premise."
    )
    return _pack(
        instruction, thought, response,
        {
            "kind": "entailment",
            "premises": ["P", "(not P) or R"],
            "conclusion": "R",
            "variables": ["P", "R"],
            "claim": True,
        },
    )


def _level2(idx):
    """Chain: P → Q, Q → R, P. Contested link in the middle (Q → R)."""
    (pv, p_phrase, _), (qv, q_phrase, _), (rv, r_phrase, _) = _atoms_for(idx, 3)
    instruction = (
        f"Consider this chain. Premise 1 (stipulated true): \"{p_phrase}\" "
        f"(P). Premise 2 (stipulated true): \"{p_phrase}\" implies "
        f"\"{q_phrase}\" (P → Q). Premise 3: "
        f"\"{q_phrase}\" implies \"{r_phrase}\" (Q → R, CONTESTED — there is "
        f"reasonable doubt about this link). Conclusion: \"{r_phrase}\" (R). Is "
        f"the chain valid? Is it sound? On what does the soundness of R depend?"
    )
    thought = (
        "The chain composes two modus ponens steps: from P and P → Q derive Q "
        "(step 1); from Q and Q → R derive R (step 2). The combined inference "
        "(P, P → Q, Q → R ⊢ R) is VALID — equivalently, the chain compresses to "
        "P ∧ (P → Q) ∧ (Q → R) ⊢ R, which is truth-preserving. For SOUNDNESS, "
        "every premise must hold: premises 1 and 2 are stipulated true, so they "
        "transmit truth through to Q. Premise 3 (Q → R) is contested — if it "
        "does not actually hold, the second modus ponens step is valid-form-"
        "but-unsound-application, and R is unsupported. Soundness of R depends "
        "specifically on premise 3, the contested link, not on the validity of "
        "the chain's form."
    )
    response = (
        "The chain is VALID (composed modus ponens). SOUNDNESS of R depends on "
        "premise 3, the contested link Q → R. Premises 1 and 2 transmit truth "
        "to Q; whether R follows depends on the contested implication. Validity "
        "holds in either case; soundness diverges with premise 3's status."
    )
    return _pack(
        instruction, thought, response,
        {
            "kind": "entailment",
            "premises": ["P", "(not P) or Q", "(not Q) or R"],
            "conclusion": "R",
            "variables": ["P", "Q", "R"],
            "claim": True,
        },
    )


def _level3(idx):
    """Head-to-head: same inference with stipulated premises vs with
    a contested premise. Shows validity holds in BOTH; soundness diverges."""
    (pv, p_phrase, _), (qv, q_phrase, _) = _atoms_for(idx, 2)
    instruction = (
        f"Compare two arguments with the SAME logical form (modus ponens). "
        f"Argument A: Premise 1 \"{p_phrase}\" (stipulated true), Premise 2 "
        f"P → Q (stipulated true), Conclusion Q. Argument B: Premise 1 "
        f"\"{p_phrase}\" (stipulated true), Premise 2 P → Q (CONTESTED — "
        f"there is reasonable doubt), "
        f"Conclusion Q. Are A and B both valid? Are A and B both sound? Explain "
        f"how validity and soundness can diverge across two arguments with the "
        f"SAME logical structure."
    )
    thought = (
        "Both A and B share the modus ponens form (P, P → Q ⊢ Q), so both are "
        "VALID — validity is a property of the FORM, indifferent to the actual "
        "truth of premises. SOUNDNESS, however, requires that ALL premises are "
        "actually true: argument A has both premises stipulated true, so A is "
        "sound within the exercise and its conclusion Q is supported. Argument B has a contested "
        "premise (the implication P → Q); if that premise does not actually "
        "hold, B is valid-but-unsound and B's conclusion Q is unsupported even "
        "though B has the same valid form as A. Two arguments with identical "
        "logical structure can therefore diverge on soundness despite agreeing "
        "on validity — the divergence locates entirely in the premises' actual "
        "truth, not in the inference."
    )
    response = (
        "Both A and B are VALID (identical modus ponens form). A is sound within "
        "the exercise because both premises are stipulated true. B's "
        "SOUNDNESS is contingent on the contested premise: if the implication "
        "holds, B is sound; if not, B is valid-but-unsound. Validity is a "
        "property of FORM; soundness adds the requirement that premises actually "
        "hold. Two arguments with identical form can diverge on soundness."
    )
    return _pack(
        instruction, thought, response,
        {
            "kind": "entailment",
            "premises": ["P", "(not P) or Q"],
            "conclusion": "Q",
            "variables": ["P", "Q"],
            "claim": True,
        },
    )
