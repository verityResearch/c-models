"""Four exact-rational probability operations with deterministic replay.

Each tier uses a genuinely different theorem or operation and emits only
integer/rational JSON operands. ``logic_oracle.check_record`` independently
recomputes the proposed result with :class:`fractions.Fraction`.
"""

from fractions import Fraction


_TOPIC = (
    "Probabilistic & Causal Reasoning: "
    "Exact Rational Probability Calculations"
)


def _rational(value: Fraction):
    return {
        "numerator": value.numerator,
        "denominator": value.denominator,
    }


def _display(value: Fraction) -> str:
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}/{value.denominator}"


def _proposal(exact: Fraction, idx: int, tier: int, *, bounded: bool):
    """Return a balanced correct/incorrect exact-rational proposal."""
    valid = ((idx // 4) + tier) % 2 == 0
    if valid:
        return exact, True
    delta = Fraction(1, 997) if bounded else Fraction(1)
    proposed = exact + delta
    if bounded and proposed > 1:
        proposed = exact - delta
    return proposed, False


def _verdict_response(exact: Fraction, proposed: Fraction, valid: bool) -> str:
    if valid:
        return f"VALID — the proposed exact result is {_display(exact)}."
    return (
        f"INVALID — the proposal {_display(proposed)} is wrong; the exact "
        f"result is {_display(exact)}."
    )


def _pack(instruction, thought, response, check):
    return {
        "instruction": instruction,
        "thought": thought,
        "response": response,
        "topic": _TOPIC,
        "_check": check,
    }


def family_exact_probability(idx, complexity=0):
    """Return conditional, Bayesian, total, or expectation reasoning."""
    complexity = max(0, min(int(complexity), 3))
    return (_conditional_counts, _bayes_posterior,
            _total_probability, _finite_expected_value)[complexity](idx)


def _conditional_counts(idx):
    joint_count, condition_count = (
        (3, 12),
        (7, 20),
        (9, 15),
        (11, 25),
    )[idx % 4]
    result = Fraction(joint_count, condition_count)
    proposed, valid = _proposal(result, idx, 0, bounded=True)
    instruction = (
        f"A finite audit has {condition_count} records with condition B, and "
        f"{joint_count} of those records also have event A. Using the integer "
        "counts, compute the conditional probability P(A | B) as an exact "
        f"reduced fraction. A proposed result is {_display(proposed)}; decide "
        "whether that proposal is VALID or INVALID."
    )
    thought = (
        "By the definition of conditional probability for a finite count "
        "space, P(A | B) = N(A intersection B) / N(B), provided N(B) is "
        f"nonzero. Here that exact rational arithmetic is {joint_count} / "
        f"{condition_count}. Reducing numerator and denominator by their "
        f"greatest common divisor gives {_display(result)}. No decimal "
        f"rounding is involved. The proposal {_display(proposed)} "
        f"{'matches' if valid else 'does not match'} that exact value."
    )
    response = _verdict_response(result, proposed, valid)
    return _pack(
        instruction,
        thought,
        response,
        {
            "kind": "probability",
            "operation": "conditional_counts",
            "joint_count": joint_count,
            "condition_count": condition_count,
            "result": _rational(proposed),
            "claim": valid,
        },
    )


def _bayes_posterior(idx):
    prior, likelihood_h, likelihood_not_h = (
        (Fraction(1, 10), Fraction(4, 5), Fraction(1, 5)),
        (Fraction(1, 20), Fraction(9, 10), Fraction(1, 10)),
        (Fraction(1, 4), Fraction(3, 4), Fraction(1, 8)),
        (Fraction(2, 5), Fraction(7, 10), Fraction(1, 5)),
    )[idx % 4]
    evidence = likelihood_h * prior + likelihood_not_h * (1 - prior)
    result = likelihood_h * prior / evidence
    proposed, valid = _proposal(result, idx, 1, bounded=True)
    instruction = (
        "For hypothesis H and evidence E, let "
        f"P(H) = {_display(prior)}, P(E | H) = {_display(likelihood_h)}, "
        f"and P(E | not H) = {_display(likelihood_not_h)}. Compute the "
        "Bayesian posterior P(H | E) exactly, retaining the base rate and "
        f"answering with a reduced fraction. A proposed result is "
        f"{_display(proposed)}; decide whether it is VALID or INVALID."
    )
    thought = (
        "Bayes theorem gives P(H | E) = P(E | H)P(H) / P(E). The evidence "
        "normalizer includes both exhaustive hypothesis branches: P(E) = "
        "P(E | H)P(H) + P(E | not H)(1 - P(H)). Substituting the exact "
        f"rational values makes P(E) = {_display(evidence)}; the H-and-E "
        f"mass is {_display(likelihood_h * prior)}. Their ratio reduces to "
        f"{_display(result)}, so the calculation preserves the stated base "
        "rate rather than replacing it with the likelihood. The proposed "
        f"value {_display(proposed)} {'equals' if valid else 'differs from'} "
        "that exact posterior."
    )
    response = _verdict_response(result, proposed, valid)
    return _pack(
        instruction,
        thought,
        response,
        {
            "kind": "probability",
            "operation": "bayes_posterior",
            "prior": _rational(prior),
            "likelihood_given_hypothesis": _rational(likelihood_h),
            "likelihood_given_not_hypothesis": _rational(likelihood_not_h),
            "result": _rational(proposed),
            "claim": valid,
        },
    )


def _total_probability(idx):
    partition, conditionals = (
        (
            (Fraction(1, 2), Fraction(1, 3), Fraction(1, 6)),
            (Fraction(1, 5), Fraction(1, 2), Fraction(4, 5)),
        ),
        (
            (Fraction(1, 4), Fraction(1, 4), Fraction(1, 2)),
            (Fraction(1, 2), Fraction(1, 3), Fraction(3, 4)),
        ),
        (
            (Fraction(1, 5), Fraction(3, 10), Fraction(1, 2)),
            (Fraction(3, 4), Fraction(1, 3), Fraction(1, 10)),
        ),
        (
            (Fraction(2, 5), Fraction(1, 5), Fraction(2, 5)),
            (Fraction(1, 4), Fraction(1, 2), Fraction(3, 4)),
        ),
    )[idx % 4]
    terms = tuple(weight * conditional for weight, conditional
                  in zip(partition, conditionals))
    result = sum(terms, Fraction(0))
    proposed, valid = _proposal(result, idx, 2, bounded=True)
    weights_text = ", ".join(_display(value) for value in partition)
    conditionals_text = ", ".join(_display(value) for value in conditionals)
    terms_text = " + ".join(_display(value) for value in terms)
    instruction = (
        "Three mutually exclusive and exhaustive source classes have "
        f"probabilities [{weights_text}]. The conditional probabilities of "
        f"event E in those classes are [{conditionals_text}], in matching "
        "order. Use the law of total probability to compute P(E) exactly. "
        f"A proposed result is {_display(proposed)}; decide whether it is "
        "VALID or INVALID."
    )
    thought = (
        "The law of total probability applies because the three source "
        "classes form a partition: their exact probabilities sum to one. "
        "For each branch, multiply its probability by P(E | branch), then "
        f"sum the disjoint branch masses. The products are {terms_text}; "
        f"their exact rational sum is {_display(result)}. This weighting is "
        "essential: adding the conditional probabilities alone would ignore "
        "the class frequencies. The proposed value "
        f"{_display(proposed)} {'matches' if valid else 'does not match'} "
        "the exact weighted sum."
    )
    response = _verdict_response(result, proposed, valid)
    return _pack(
        instruction,
        thought,
        response,
        {
            "kind": "probability",
            "operation": "total_probability",
            "partition_probabilities": [
                _rational(value) for value in partition
            ],
            "event_given_partition": [
                _rational(value) for value in conditionals
            ],
            "result": _rational(proposed),
            "claim": valid,
        },
    )


def _finite_expected_value(idx):
    outcomes, probabilities = (
        ((-2, 0, 3), (Fraction(1, 4), Fraction(1, 2), Fraction(1, 4))),
        ((-5, 1, 7), (Fraction(1, 5), Fraction(1, 2), Fraction(3, 10))),
        ((-3, 2, 8), (Fraction(1, 6), Fraction(1, 2), Fraction(1, 3))),
        ((-8, 4, 12), (Fraction(1, 4), Fraction(1, 2), Fraction(1, 4))),
    )[idx % 4]
    terms = tuple(outcome * probability
                  for outcome, probability in zip(outcomes, probabilities))
    result = sum(terms, Fraction(0))
    proposed, valid = _proposal(result, idx, 3, bounded=False)
    outcomes_text = ", ".join(str(value) for value in outcomes)
    probabilities_text = ", ".join(
        _display(value) for value in probabilities)
    terms_text = " + ".join(_display(value) for value in terms)
    instruction = (
        f"A finite random variable X has outcomes [{outcomes_text}] with "
        f"matching probabilities [{probabilities_text}]. Compute the expected "
        "value E[X] as an exact reduced fraction; retain negative outcomes. "
        f"A proposed result is {_display(proposed)}; decide whether it is "
        "VALID or INVALID."
    )
    thought = (
        "By the definition of expected value for a finite random variable, "
        "E[X] is the probability-weighted sum of every outcome, including "
        "losses. The probabilities sum exactly to one. Multiplying each "
        f"outcome by its matching probability gives {terms_text}; summing "
        f"these signed rational terms gives E[X] = {_display(result)}. "
        "Dropping the negative term would change the distribution and the "
        "expectation. The proposed value "
        f"{_display(proposed)} {'matches' if valid else 'does not match'} "
        "that exact signed sum."
    )
    response = _verdict_response(result, proposed, valid)
    return _pack(
        instruction,
        thought,
        response,
        {
            "kind": "probability",
            "operation": "finite_expected_value",
            "outcomes": list(outcomes),
            "probabilities": [
                _rational(value) for value in probabilities
            ],
            "result": _rational(proposed),
            "claim": valid,
        },
    )
