"""Exact-rational probability oracle, family, and replay regressions."""

import copy
from fractions import Fraction
import sys
from pathlib import Path

import pytest


ENG_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ENG_ROOT.parent
for path in (ENG_ROOT, ENG_ROOT / "scripts", REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from english_families import ENGLISH_FAMILIES  # noqa: E402
from english_topics.family_exact_probability import (  # noqa: E402
    family_exact_probability,
)
from logic_oracle import (  # noqa: E402
    check_record,
    probability_record_values,
)
from scripts import generate_english_candidates as generator  # noqa: E402
from src.verification.thought_gate import verify_thought  # noqa: E402


TOPIC = (
    "Probabilistic & Causal Reasoning: "
    "Exact Rational Probability Calculations"
)


def _r(numerator, denominator=1):
    return {"numerator": numerator, "denominator": denominator}


def _conditional(*, result=None, claim=True):
    return {
        "kind": "probability",
        "operation": "conditional_counts",
        "joint_count": 3,
        "condition_count": 12,
        "result": result or _r(1, 4),
        "claim": claim,
    }


def _bayes():
    return {
        "kind": "probability",
        "operation": "bayes_posterior",
        "prior": _r(1, 10),
        "likelihood_given_hypothesis": _r(4, 5),
        "likelihood_given_not_hypothesis": _r(1, 5),
        "result": _r(4, 13),
        "claim": True,
    }


def _total():
    return {
        "kind": "probability",
        "operation": "total_probability",
        "partition_probabilities": [_r(1, 2), _r(1, 3), _r(1, 6)],
        "event_given_partition": [_r(1, 5), _r(1, 2), _r(4, 5)],
        "result": _r(2, 5),
        "claim": True,
    }


def _expectation():
    return {
        "kind": "probability",
        "operation": "finite_expected_value",
        "outcomes": [-2, 0, 3],
        "probabilities": [_r(1, 4), _r(1, 2), _r(1, 4)],
        "result": _r(1, 4),
        "claim": True,
    }


@pytest.mark.parametrize(
    ("record", "expected"),
    (
        (_conditional(), Fraction(1, 4)),
        (_bayes(), Fraction(4, 13)),
        (_total(), Fraction(2, 5)),
        (_expectation(), Fraction(1, 4)),
    ),
)
def test_four_probability_operations_recompute_exactly(record, expected):
    recomputed, proposed = probability_record_values(record)
    assert recomputed == proposed == expected
    assert check_record(record)


def test_bayes_against_direct_finite_population_counts():
    universe = set(range(4))
    events = [{value for value in universe if mask & (1 << value)} for mask in range(16)]
    for hypothesis in events:
        complement = universe - hypothesis
        for evidence in events:
            joint = len(hypothesis & evidence)
            record = {
                "kind": "probability", "operation": "bayes_posterior", "claim": True,
                "prior": _r(len(hypothesis), len(universe)),
                # Null prior branches contribute zero regardless of the assigned
                # likelihood; choose zero without dividing by an empty event.
                "likelihood_given_hypothesis": _r(joint, len(hypothesis)) if hypothesis else _r(0),
                "likelihood_given_not_hypothesis": (
                    _r(len(complement & evidence), len(complement)) if complement else _r(0)),
                "result": _r(joint, len(evidence)) if evidence else _r(0),
            }
            if not evidence:
                for claim in [False, True]:
                    with pytest.raises(ValueError, match="undefined.*evidence"):
                        check_record({**record, "claim": claim})
                continue
            expected = Fraction(joint, len(evidence))
            assert probability_record_values(record) == (expected, expected)
            assert check_record({**record, "claim": True}) is True, record
            assert check_record({**record, "claim": False}) is False, record
            wrong = {**record, "result": _r(1 if expected == 0 else 0)}
            assert check_record({**wrong, "claim": True}) is False, wrong
            assert check_record({**wrong, "claim": False}) is True, wrong


def test_positive_and_negative_probability_claims_are_rederived():
    assert check_record(_conditional(claim=True))
    assert check_record(_conditional(result=_r(1, 3), claim=False))
    assert not check_record(_conditional(result=_r(1, 3), claim=True))
    assert not check_record(_conditional(result=_r(1, 4), claim=False))


def _mutated(base, path, value):
    result = copy.deepcopy(base)
    cursor = result
    for key in path[:-1]:
        cursor = cursor[key]
    cursor[path[-1]] = value
    return result


@pytest.mark.parametrize(
    ("record", "message"),
    (
        (_mutated(_conditional(), ("joint_count",), True), "must be an integer"),
        (_mutated(_conditional(), ("joint_count",), 1.0), "must be an integer"),
        (_mutated(_conditional(), ("joint_count",), 1_000_001), "must be in"),
        (_mutated(_bayes(), ("prior", "numerator"), False), "must be an integer"),
        (_mutated(_bayes(), ("prior", "numerator"), 0.25), "must be an integer"),
        (_mutated(_bayes(), ("prior", "denominator"), 0), "must be in"),
        (_mutated(_bayes(), ("prior", "denominator"), -5), "must be in"),
        (_mutated(_conditional(), ("result",), _r(2, 1)), "between 0 and 1"),
        (_mutated(_conditional(), ("claim",), "true"), "claim.*bool"),
        (_mutated(_conditional(), ("claim",), 1), "claim.*bool"),
        (_mutated(_expectation(), ("outcomes", 0), True), "must be an integer"),
        (
            {
                **_total(),
                "partition_probabilities": [_r(1, 9) for _ in range(9)],
                "event_given_partition": [_r(1, 2) for _ in range(9)],
            },
            "between 2 and 8",
        ),
        (
            {**_total(), "event_given_partition": [_r(1, 2), _r(1, 2)]},
            "equal length",
        ),
        (
            {**_total(), "partition_probabilities": [_r(1, 2)] * 3},
            "sum exactly to 1",
        ),
        (
            {
                **_bayes(),
                "prior": _r(0),
                "likelihood_given_not_hypothesis": _r(0),
            },
            "evidence probability is zero",
        ),
        ({**_conditional(), "unexpected": 1}, "extra=.*unexpected"),
        ({**_conditional(), "operation": "ratio_guess"}, "unknown probability"),
    ),
)
def test_probability_schema_rejects_malformed_or_unbounded_records(
    record, message
):
    with pytest.raises(ValueError, match=message):
        check_record(record)


def test_probability_schema_rejects_nonobject_and_missing_claim():
    with pytest.raises(ValueError, match="JSON object"):
        check_record([])
    missing = _conditional()
    del missing["claim"]
    with pytest.raises(ValueError, match="missing=.*claim"):
        check_record(missing)


def test_probability_canonical_keys_ignore_numbers_but_preserve_structure():
    tier_samples = [family_exact_probability(7, tier) for tier in range(4)]
    tier_keys = {
        generator.sample_skeleton({"_check": sample["_check"]})
        for sample in tier_samples
    }
    assert len(tier_keys) == 4

    # Same operation/arity/truth class, different instance values and exact
    # answer: one reasoning structure.
    assert generator.sample_skeleton({"_check": _conditional()}) == (
        generator.sample_skeleton({
            "_check": {
                **_conditional(),
                "joint_count": 7,
                "condition_count": 20,
                "result": _r(7, 20),
            }
        })
    )

    two_branch = {
        **_total(),
        "partition_probabilities": [_r(1, 2), _r(1, 2)],
        "event_given_partition": [_r(1, 4), _r(3, 4)],
        "result": _r(1, 2),
    }
    assert generator.sample_skeleton({"_check": two_branch}) != (
        generator.sample_skeleton({"_check": _total()})
    )
    assert generator.sample_skeleton({"_check": _conditional()}) != (
        generator.sample_skeleton({
            "_check": _conditional(result=_r(1, 3), claim=False)
        })
    )


def test_probability_structure_exposes_types_and_arity_not_values():
    conditional = generator.canonical_check_structure(_conditional())
    total = generator.canonical_check_structure(_total())
    expectation = generator.canonical_check_structure(_expectation())

    assert conditional["input_shape"] == {
        "joint_count": "integer",
        "condition_count": "integer",
    }
    assert total["input_shape"]["partition_probabilities"] == ["rational", 3]
    assert expectation["input_shape"]["outcomes"] == ["integer", 3]
    assert "numerator" not in repr((conditional, total, expectation))


def test_family_auto_registers_and_every_tier_passes_oracle_and_thought_gate():
    names = {family.__name__ for family in ENGLISH_FAMILIES}
    assert "family_exact_probability" in names
    for idx in (0, 1, 7, 42):
        for tier in range(4):
            sample = family_exact_probability(idx, tier)
            assert sample["topic"] == TOPIC
            assert sample["_check"]["operation"] in {
                "conditional_counts",
                "bayes_posterior",
                "total_probability",
                "finite_expected_value",
            }
            assert check_record(sample["_check"])
            gate = verify_thought(sample["thought"], require_citation=True)
            assert gate["passed"], gate["errors"]


def test_probability_family_emits_balanced_recomputed_polarities():
    claims = [
        family_exact_probability(idx, tier)["_check"]["claim"]
        for idx in range(8)
        for tier in range(4)
    ]
    assert claims.count(True) == claims.count(False) == 16
    assert all(
        check_record(family_exact_probability(idx, tier)["_check"])
        for idx in range(8)
        for tier in range(4)
    )


def test_probability_citation_markers_are_narrow_and_substantive():
    substantive = (
        "Bayes theorem multiplies the prior by the conditional likelihood, "
        "then divides that branch mass by the exact evidence normalizer."
    )
    assert verify_thought(substantive, require_citation=True)["passed"]
    assert not verify_thought("Bayes theorem", require_citation=True)["passed"]
    generic = (
        "This long paragraph says that some numbers were calculated, but it "
        "does not identify any formal probability theorem or exact operation."
    )
    assert not verify_thought(generic, require_citation=True)["passed"]


@pytest.mark.parametrize(
    "ordinary_prose",
    (
        "The expected value in the configuration file is a nonempty UTF-8 "
        "string.",
        "The code review says the expected value should be copied before the "
        "parser validates the field.",
    ),
)
def test_ordinary_expected_value_prose_is_not_a_probability_citation(
    ordinary_prose,
):
    assert not verify_thought(
        ordinary_prose, require_citation=True
    )["passed"]


@pytest.mark.parametrize(
    "formal_expectation",
    (
        "The expected value for a finite random variable is the weighted sum "
        "of its outcomes under the probability mass function.",
        "Computing E[X] requires multiplying each finite outcome by its exact "
        "probability and summing the resulting terms.",
        "A probability-weighted expectation includes every outcome in the "
        "finite support, including negative losses.",
    ),
)
def test_mathematical_expectation_context_remains_a_citation(formal_expectation):
    assert verify_thought(
        formal_expectation, require_citation=True
    )["passed"]


def test_probability_family_exact_replay_and_corruption_rejection():
    family_index = next(
        index for index, family in enumerate(generator._load_families())
        if family.__name__ == "family_exact_probability"
    )
    oracle = generator._load_logic_oracle()

    for tier in range(4):
        candidate = generator.build_family_candidate(
            900 + tier,
            complexity=tier,
            family_index=family_index,
        )
        valid, errors = generator.validate_candidate(candidate)
        assert valid, errors
        assert oracle.check_sample_binding(
            candidate["_check"],
            candidate["instruction"],
            candidate["thought"],
            candidate["response"],
        )

        corrupted = copy.deepcopy(candidate)
        corrupted["response"] += " The exact answer is instead 0/1."
        assert not oracle.check_sample_binding(
            corrupted["_check"],
            corrupted["instruction"],
            corrupted["thought"],
            corrupted["response"],
        )

        forged = copy.deepcopy(candidate)
        forged["_check"]["result"] = _r(0)
        forged["_check"]["sample_sha256"] = oracle.sample_sha256(
            forged["instruction"], forged["thought"], forged["response"])
        with pytest.raises(ValueError, match="does not reproduce"):
            oracle.check_sample_binding(
                forged["_check"],
                forged["instruction"],
                forged["thought"],
                forged["response"],
            )
