"""Tests for the holdout-disjoint English judge diagnostic pilot."""

from __future__ import annotations

import pytest

import build_holdout_v2_judge_pilot as builder


def _row(index: int, family: str, claim: bool) -> dict:
    return {
        "instruction": f"Determine whether claim {index} follows from premise {index}.",
        "thought": "The supplied finite oracle determines the requested truth value exactly.",
        "response": f"Oracle v1: {'true' if claim else 'false'}",
        "generation": {"family_name": family},
        "_check": {"kind": "entailment", "claim": claim},
    }


def test_build_pilot_excludes_protected_rows_and_pairs_polarities():
    protected = [_row(0, "family-a", True)]
    candidates = protected + [
        _row(index, f"family-{index % 3}", bool(index % 2))
        for index in range(1, 10)
    ]

    pilot = builder.build_pilot(candidates, protected, pair_count=6)

    assert pilot["non_authoritative"] is True
    assert pilot["protected_holdout_excluded"] is True
    assert pilot["pair_count"] == 6
    assert pilot["case_count"] == 12
    protected_fingerprint = builder.candidate_fingerprint(protected[0])
    assert all(case["source_fingerprint"] != protected_fingerprint
               for case in pilot["cases"])
    for valid, invalid in zip(pilot["cases"][::2], pilot["cases"][1::2]):
        assert valid["pair_id"] == invalid["pair_id"]
        assert valid["expected_pass"] is True
        assert invalid["expected_pass"] is False
        assert valid["response"] != invalid["response"]


def test_build_pilot_rejects_insufficient_disjoint_pairs():
    rows = [_row(0, "family-a", True)]

    with pytest.raises(ValueError, match="only 0 disjoint pilot pairs"):
        builder.build_pilot(rows, rows, pair_count=1)


def test_build_pilot_can_promote_candidate_thought_for_reference_diagnostic():
    rows = [_row(1, "family-a", True)]

    pilot = builder.build_pilot(
        rows, [], pair_count=1, valid_response_source="candidate_thought")

    assert pilot["valid_response_source"] == "candidate_thought"
    assert pilot["cases"][0]["response"] == rows[0]["thought"]
    assert pilot["cases"][1]["response"] == "Oracle v1: false"


def test_build_pilot_can_replay_family_natural_response():
    import generate_english_candidates as generator
    row = generator.build_family_candidate(2401, complexity=0, family_index=10)

    pilot = builder.build_pilot(
        [row], [], pair_count=1,
        valid_response_source="family_natural_response")

    assert pilot["cases"][0]["response"].startswith("Yes, axiom T")
    assert pilot["cases"][1]["response"].startswith("No, axiom T")
    assert pilot["cases"][1]["mutation"] == \
        builder.NATURAL_POLARITY_MUTATION


def test_family_natural_response_includes_exact_probability():
    import generate_english_candidates as generator

    families = generator._load_families()
    family_index = next(
        index for index, family in enumerate(families)
        if family.__name__ == "family_exact_probability"
    )
    row = generator.build_family_candidate(
        2401, complexity=0, family_index=family_index)

    pilot = builder.build_pilot(
        [row], [], pair_count=1,
        valid_response_source="family_natural_response")
    valid, invalid = pilot["cases"]

    assert valid["family_name"] == "family_exact_probability"
    assert valid["response"].startswith(("VALID", "INVALID"))
    assert invalid["response"].startswith(
        "INVALID" if valid["response"].startswith("VALID") else "VALID")
    assert invalid["mutation"] == builder.NATURAL_POLARITY_MUTATION


def test_family_natural_response_still_binds_probability_source_triplet():
    import generate_english_candidates as generator

    families = generator._load_families()
    family_index = next(
        index for index, family in enumerate(families)
        if family.__name__ == "family_exact_probability"
    )
    row = generator.build_family_candidate(
        2401, complexity=0, family_index=family_index)
    row["response"] += " drift"

    with pytest.raises(ValueError, match="source response drifted"):
        builder.build_pilot(
            [row], [], pair_count=1,
            valid_response_source="family_natural_response")


def test_natural_negative_flips_user_answer_not_internal_oracle_claim():
    import generate_english_candidates as generator

    families = generator._load_families()
    family_index = next(
        index for index, family in enumerate(families)
        if family.__name__ == "family_proof_by_contradiction"
    )
    row = generator.build_family_candidate(
        2407, complexity=0, family_index=family_index)

    pilot = builder.build_pilot(
        [row], [], pair_count=1,
        valid_response_source="family_natural_response")
    valid, invalid = pilot["cases"]

    assert '"the package is sealed" is false' in valid["response"]
    assert '"the package is sealed" is true' in invalid["response"]
    assert invalid["response"] != "Oracle v1: false"
    assert invalid["mutation"] == builder.NATURAL_POLARITY_MUTATION


def test_natural_negative_fails_closed_without_polarity_anchor():
    with pytest.raises(ValueError, match="no supported answer-polarity token"):
        builder.natural_answer_polarity_flip("A conclusion follows by detachment.")
    with pytest.raises(ValueError, match="no supported answer-polarity token"):
        builder.natural_answer_polarity_flip(
            "A conclusion follows by detachment. An unrelated example is false.")


@pytest.mark.parametrize(
    ("response", "mutated"),
    [
        ("Valid -- the form holds.", "Invalid -- the form holds."),
        ("(P or Q) evaluates to True.", "(P or Q) evaluates to False."),
        ("The set is SATISFIABLE.", "The set is UNSATISFIABLE."),
        (
            "Form A is valid; for contrast, Form B is invalid.",
            "Form A is invalid; for contrast, Form B is invalid.",
        ),
        (
            "Q must hold, by disjunctive syllogism.",
            "Q need not hold, by disjunctive syllogism.",
        ),
        (
            "The derivation is complete. The forms are logically equivalent.",
            "The derivation is complete. The forms are not logically equivalent.",
        ),
    ],
)
def test_natural_negative_preserves_case_while_flipping_first_verdict(
    response: str, mutated: str,
) -> None:
    assert builder.natural_answer_polarity_flip(response) == mutated


def test_build_pilot_excludes_promoted_holdout_source_fingerprint():
    protected_source = _row(0, "family-a", True)
    protected = dict(protected_source)
    protected["response"] = "A natural reference answer."
    protected["reference_promotion"] = {
        "source_candidate_fingerprint": builder.candidate_fingerprint(
            protected_source),
    }
    candidate = _row(1, "family-b", False)

    pilot = builder.build_pilot([protected_source, candidate], [protected], pair_count=1)

    assert pilot["cases"][0]["source_fingerprint"] == \
        builder.candidate_fingerprint(candidate)


def test_build_pilot_excludes_protected_coordinate_after_source_repair():
    protected = _row(0, "family-a", True)
    protected["generation"].update({"global_index": 7, "complexity": 0})
    protected["reference_promotion"] = {
        "family_name": "family-a",
        "global_index": 7,
        "complexity": 0,
        "source_candidate_fingerprint": builder.candidate_fingerprint(protected),
    }
    repaired = _row(1, "family-a", False)
    repaired["generation"].update({"global_index": 7, "complexity": 0})
    fallback = _row(2, "family-b", True)
    fallback["generation"].update({"global_index": 8, "complexity": 0})

    pilot = builder.build_pilot(
        [repaired, fallback], [protected], pair_count=1)

    assert all(
        case["source_fingerprint"] == builder.candidate_fingerprint(fallback)
        for case in pilot["cases"]
    )


def test_build_pilot_excludes_prior_pilot_source_fingerprint():
    rows = [_row(index, f"family-{index}", bool(index % 2))
            for index in range(3)]
    excluded = builder.candidate_fingerprint(rows[0])

    pilot = builder.build_pilot(
        rows, [], pair_count=1,
        excluded_source_fingerprints={excluded})

    assert all(case["source_fingerprint"] != excluded
               for case in pilot["cases"])
