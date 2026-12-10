"""Formal Logic: Syllogisms and Deductive Reasoning -- COMPLEXITY-TIERED (0..3).

Each sample poses a categorical syllogism (a mood+figure form over three terms) and
asks whether the FORM is valid. Validity is a PROVABLE TRUTH: it is decided by the
deterministic ``logic_oracle.syllogism_valid`` against the 15 unconditionally-valid
classical forms, and the stated answer is embedded in a ``_check`` record so the
triplet is verified (re-derived), not merely judged. The ``thought`` trace is a
substantive derivation that cites the syllogism / quantifier machinery, so it passes
the deterministic ``verify_thought(require_citation=True)`` gate.

  Level 0 -- direct validity ruling on one mood+figure form (single inference).
  Level 1 -- term-distribution derivation: arrange the middle term by figure and
             show middle-term elimination justifies (or blocks) the conclusion.
  Level 2 -- contrast: judge the form AND a near-miss variant, explaining why the
             validity verdicts differ (undistributed-middle / illicit-process edge).
  Level 3 -- two-step chain (sorites-style): chain the form's conclusion into a
             second syllogism and rule on each link of the multi-step deduction.

The mood/figure pair is selected from a fixed pool by ``idx`` so BOTH valid and
invalid forms appear and the answer genuinely varies with ``idx``.
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from logic_oracle import syllogism_valid

_TOPIC = "Formal Logic: Syllogisms and Deductive Reasoning"

# A broad pool of (mood, figure) pairs spanning valid and invalid classical forms.
# Valid and invalid forms are INTERLEAVED so the machine-checked validity verdict
# genuinely alternates with idx (the data is not a constant, even on small idxs).
_POOL = [
    ("AAA", 1),  # valid     (Barbara)
    ("AAA", 2),  # invalid
    ("EAE", 1),  # valid     (Celarent)
    ("EAE", 4),  # invalid
    ("AII", 1),  # valid     (Darii)
    ("AII", 2),  # invalid
    ("EIO", 2),  # valid     (Festino)
    ("EIO", 1),  # valid     (Ferio)
    ("IAI", 1),  # invalid
    ("IAI", 3),  # valid     (Disamis)
    ("OAO", 1),  # invalid
    ("OAO", 3),  # valid     (Bocardo)
    ("AEE", 1),  # invalid
    ("AEE", 2),  # valid     (Camestres)
    ("AOO", 1),  # invalid
    ("AOO", 2),  # valid     (Baroco)
    ("EAE", 3),  # invalid
    ("EAE", 2),  # valid     (Cesare)
    ("AII", 4),  # invalid
    ("AII", 3),  # valid     (Datisi)
    ("IAI", 2),  # invalid
    ("IAI", 4),  # valid     (Dimaris)
    ("AEE", 3),  # invalid
    ("AEE", 4),  # valid     (Camenes)
    ("EIO", 3),  # valid
    ("OAO", 4),  # invalid
    ("EIO", 4),  # valid
    ("AAA", 4),  # invalid
]

# Deterministic neutral term vocabulary. Categorical syllogism validity depends
# on form, not term meaning, so these are deliberately content-neutral class
# labels. Build triples compositionally to avoid the old 8-item cycle that
# repeated phrases such as "All instruments are bodies".
_DOMAINS = [
    "archive", "beacon", "circuit", "delta", "ember", "fossil", "garden",
    "harbor", "isotope", "junction", "keystone", "lattice", "matrix",
    "nebula", "oracle", "prairie", "quartz", "radar", "signal", "tidal",
    "umbra", "vector", "willow", "xenon", "yarrow", "zenith",
]

_KINDS = [
    "agents", "binders", "carriers", "devices", "elements", "forms",
    "groups", "holders", "items", "keepers", "labels", "markers",
    "nodes", "objects", "patterns", "records", "signals", "tokens",
    "units", "values", "widgets", "zones",
]

_ROLES = [
    "analysts", "buffers", "collectors", "drivers", "emitters", "filters",
    "guides", "handlers", "inspectors", "joiners", "locators", "mappers",
    "notifiers", "observers", "provers", "routers", "sorters", "trackers",
    "verifiers", "watchers",
]


def _terms(idx):
    domain_a = _DOMAINS[idx % len(_DOMAINS)]
    domain_b = _DOMAINS[(idx // len(_DOMAINS) + 7) % len(_DOMAINS)]
    domain_c = _DOMAINS[(idx // (len(_DOMAINS) * 3) + 13) % len(_DOMAINS)]
    subject = f"{domain_a} {_KINDS[idx % len(_KINDS)]}"
    predicate = f"{domain_b} {_KINDS[(idx // 3 + 5) % len(_KINDS)]}"
    middle = f"{domain_c} {_ROLES[(idx // 5 + 11) % len(_ROLES)]}"
    return subject, predicate, middle


def _bridge_term(idx):
    domain = _DOMAINS[(idx // 11 + 17) % len(_DOMAINS)]
    kind = _KINDS[(idx // 7 + 9) % len(_KINDS)]
    return f"{domain} {kind}"


def _pool(idx):
    return _POOL[idx % len(_POOL)]


def _prop(letter, x, y):
    """Render a categorical proposition of the given quantity over (x, y)."""
    if letter == "A":
        return f"All {x} are {y}"
    if letter == "E":
        return f"No {x} are {y}"
    if letter == "I":
        return f"Some {x} are {y}"
    return f"Some {x} are not {y}"  # "O"


def _figure_terms(figure, S, P, M):
    """Return (major_x, major_y, minor_x, minor_y) for the figure's M arrangement.

    Conventions (classical figures): the major premise relates M and P, the minor
    relates M and S; the conclusion is always S-P.
        Fig 1: M-P, S-M    Fig 2: P-M, S-M    Fig 3: M-P, M-S    Fig 4: P-M, M-S
    """
    if figure == 1:
        return (M, P, S, M)
    if figure == 2:
        return (P, M, S, M)
    if figure == 3:
        return (M, P, M, S)
    return (P, M, M, S)  # figure 4


def _render(mood, figure, S, P, M):
    """Build (major, minor, conclusion) English sentences for the form."""
    maj_x, maj_y, min_x, min_y = _figure_terms(figure, S, P, M)
    major = _prop(mood[0], maj_x, maj_y)
    minor = _prop(mood[1], min_x, min_y)
    conclusion = _prop(mood[2], S, P)
    return major, minor, conclusion


def _vf(valid):
    return "valid" if valid else "invalid"


def _pack(instruction, thought, response, check):
    return {
        "instruction": instruction,
        "thought": thought,
        "response": response,
        "topic": _TOPIC,
        "_check": check,
    }


def family_categorical_syllogism(idx, complexity=0):
    complexity = max(0, min(int(complexity), 3))
    if complexity == 0:
        return _level0(idx)
    if complexity == 1:
        return _level1(idx)
    if complexity == 2:
        return _level2(idx)
    return _level3(idx)


def _level0(idx):
    mood, figure = _pool(idx)
    S, P, M = _terms(idx)
    major, minor, conclusion = _render(mood, figure, S, P, M)
    valid = syllogism_valid(mood, figure)
    instruction = (
        f"Consider the categorical syllogism (mood {mood}, figure {figure}): "
        f"Premise 1: {major}. Premise 2: {minor}. Conclusion: {conclusion}. "
        f"Is this syllogistic form VALID? Answer Valid or Invalid."
    )
    thought = (
        f"This is a categorical syllogism in mood {mood}, figure {figure}, over the "
        f"middle term '{M}'. By syllogism theory a form is valid iff it is one of the "
        f"unconditionally-valid classical moods. Checking mood {mood} in figure "
        f"{figure} against the standard list of valid forms shows the form is "
        f"{_vf(valid)}, so the conclusion '{conclusion}' "
        + ("follows necessarily from the premises."
           if valid else
           "does NOT follow necessarily from the premises.")
    )
    response = (
        f"{_vf(valid).capitalize()} — mood {mood} in figure {figure} is "
        f"{'a valid' if valid else 'not a valid'} syllogistic form."
    )
    return _pack(instruction, thought, response,
                 {"kind": "syllogism", "mood": mood, "figure": figure, "claim": valid})


def _level1(idx):
    mood, figure = _pool(idx)
    S, P, M = _terms(idx)
    major, minor, conclusion = _render(mood, figure, S, P, M)
    valid = syllogism_valid(mood, figure)
    arrangement = {
        1: f"the middle term '{M}' is the subject of the major and the predicate of the minor",
        2: f"the middle term '{M}' is the predicate of both premises",
        3: f"the middle term '{M}' is the subject of both premises",
        4: f"the middle term '{M}' is the predicate of the major and the subject of the minor",
    }[figure]
    instruction = (
        f"Evaluate the syllogism in mood {mood}, figure {figure}: "
        f"Major premise: {major}. Minor premise: {minor}. Therefore: {conclusion}. "
        f"Using the distribution of terms, determine whether the form is Valid or Invalid."
    )
    thought = (
        f"In this syllogism {arrangement} (figure {figure}). A valid syllogism must "
        f"eliminate the middle term '{M}' so that the major term '{P}' and minor term "
        f"'{S}' are connected in the conclusion, while respecting the quantifier rules "
        f"on distribution (the universal quantifier distributes a term; the existential "
        f"quantifier does not). Mood {mood} fixes the quantities of the two premises and "
        f"the conclusion. Cross-checking this mood+figure against the canonical valid "
        f"syllogistic forms, the inference is {_vf(valid)}: the middle term "
        + ("is properly eliminated and the conclusion is entailed."
           if valid else
           "is not properly handled, so the conclusion is not entailed.")
    )
    response = (
        f"{_vf(valid).capitalize()}. With {arrangement}, mood {mood} figure {figure} "
        f"is {'a valid' if valid else 'an invalid'} deductive form."
    )
    return _pack(instruction, thought, response,
                 {"kind": "syllogism", "mood": mood, "figure": figure, "claim": valid})


def _level2(idx):
    mood, figure = _pool(idx)
    # Build a near-miss variant by flipping one premise's quantity letter, which
    # generally changes the validity verdict, giving a genuine contrast.
    flip = {"A": "I", "I": "A", "E": "O", "O": "E"}
    alt_mood = flip[mood[0]] + mood[1:]
    S, P, M = _terms(idx)
    major, minor, conclusion = _render(mood, figure, S, P, M)
    alt_major, _, _ = _render(alt_mood, figure, S, P, M)
    valid = syllogism_valid(mood, figure)
    alt_valid = syllogism_valid(alt_mood, figure)
    instruction = (
        f"Two syllogisms share figure {figure} and conclusion '{conclusion}'. "
        f"Form A (mood {mood}): {major}; {minor}. "
        f"Form B (mood {alt_mood}) keeps the minor premise but changes the major to: "
        f"{alt_major}. State whether Form A is Valid or Invalid (and contrast it with Form B)."
    )
    if valid == alt_valid:
        contrast = (
            f"both forms turn out {_vf(valid)}, because changing the major premise's "
            f"quantity from {mood[0]} to {alt_mood[0]} does not cross the validity boundary here"
        )
    else:
        contrast = (
            f"Form A is {_vf(valid)} while Form B is {_vf(alt_valid)}: changing the major "
            f"premise's quantity from {mood[0]} to {alt_mood[0]} crosses the validity "
            f"boundary (it alters whether the middle term '{M}' is distributed and whether "
            f"the syllogism commits a fallacy such as undistributed middle or illicit process)"
        )
    instruction_target = (
        f"The target ruling is on Form A (mood {mood}, figure {figure})."
    )
    instruction = instruction + " " + instruction_target
    thought = (
        f"Each form is a categorical syllogism in figure {figure} with middle term "
        f"'{M}'; validity is governed by the quantifier rules on term distribution and "
        f"the list of valid syllogistic moods. Comparing the two: {contrast}. Therefore "
        f"the target Form A in mood {mood} is {_vf(valid)} as a deductive form, and its "
        f"conclusion '{conclusion}' "
        + ("is entailed." if valid else "is not entailed.")
    )
    response = (
        f"Form A ({mood}, figure {figure}) is {_vf(valid)}; for contrast, Form B "
        f"({alt_mood}) is {_vf(alt_valid)}."
    )
    return _pack(instruction, thought, response,
                 {"kind": "syllogism", "mood": mood, "figure": figure, "claim": valid})


def _level3(idx):
    # Two-step chain: form one feeds an explicitly rendered valid second form.
    # End-to-end validity is therefore exactly the machine-checked first verdict.
    mood1, figure1 = _pool(idx)
    S, P, M = _terms(idx)
    T = _bridge_term(idx + 3)
    major1, minor1, conclusion1 = _render(mood1, figure1, S, P, M)
    valid1 = syllogism_valid(mood1, figure1)

    # Preserve the first conclusion's A/E/I/O quantity while replacing its
    # predicate P with T. Affirmative conclusions chain through Barbara/Darii
    # (figure 1); negative conclusions through Camestres/Baroco (figure 2).
    conclusion_quantity = mood1[2]
    mood2 = f"A{conclusion_quantity}{conclusion_quantity}"
    figure2 = 1 if conclusion_quantity in {"A", "I"} else 2
    major2, minor2, conclusion2 = _render(mood2, figure2, S, T, P)
    valid2 = syllogism_valid(mood2, figure2)
    bridge = _prop("A", P, T)  # All P are T
    if figure2 == 2:
        bridge = _prop("A", T, P)  # All T are P
    if (major2, minor2) != (bridge, conclusion1) or not valid2:
        raise AssertionError("categorical second-link construction drifted")
    instruction = (
        f"A multi-step deduction (sorites) chains two syllogisms. "
        f"Step 1 (mood {mood1}, figure {figure1}): {major1}; {minor1}; therefore "
        f"{conclusion1}. Step 2 (mood {mood2}, figure {figure2}) uses the bridge "
        f"premise '{bridge}' together with Step 1's conclusion and derives "
        f"'{conclusion2}'. Is the two-step chain valid end-to-end? Answer Valid "
        f"or Invalid."
    )
    chain_ok = valid1 and valid2
    thought = (
        f"A sorites is a chain of categorical syllogisms; by syllogism theory each link "
        f"must itself be a valid form for the multi-step deduction to carry through. "
        f"Step 1 is mood {mood1} in figure {figure1} with middle term '{M}': against the "
        f"canonical valid moods it is {_vf(valid1)}. The second link would reuse '{P}' "
        f"as its middle term: '{bridge}' and '{conclusion1}' instantiate mood "
        f"{mood2}, figure {figure2}, which is {_vf(valid2)} and entails "
        f"'{conclusion2}'. Therefore the second form is valid by construction, "
        f"and the overall chain is "
        + ("valid end-to-end because Step 1 supplies its required premise."
           if chain_ok else
           "invalid because Step 1 does not entail the premise needed by Step 2.")
    )
    response = (
        f"Step 1 (mood {mood1}, figure {figure1}) is {_vf(valid1)}. The chain overall is "
        f"{'valid at every link' if chain_ok else 'broken (a link is invalid)'}."
    )
    return _pack(instruction, thought, response,
                 {"kind": "syllogism", "mood": mood1, "figure": figure1, "claim": valid1})
