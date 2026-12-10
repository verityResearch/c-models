from fractions import Fraction

import verify_prob_text as V

CASES = [  # (prompt, exact answer computed by hand)
    ("A bag contains 2 red marbles and 1 white marbles. Someone takes 2 marbles at random, never putting one back. "
     "What is the exact chance that exactly 0 of the marbles taken are red?", Fraction(0)),
    ("Inside a jar sit 1 black beads together with 1 blue beads. Pulling 2 of them blindly, replacing each one after it "
     "is drawn, how likely is it that precisely 1 come out blue?", Fraction(1, 2)),
    ("You reach into a box of 2 amber and 2 green tokens and remove 2 at random, keeping each one out once drawn. "
     "Find the probability that the count of amber tokens you removed is exactly 1.", Fraction(2, 3)),
    ("Two fair six-sided dice are rolled. What is the exact probability that their total is equals 7?", Fraction(1, 6)),
    ("A pair of fair six-sided cubes is thrown once. How likely is it that the two faces add up to a value at least 13?",
     Fraction(0)),
    ("Roll two fair number cubes, each with faces 1 through 6. Find the probability that the combined score is at most 12.",
     Fraction(1)),
    ("Two fair six-sided dice are rolled, and you learn that at least one die shows a 6. Under that information, what is "
     "the exact probability that the total is 12?", Fraction(1, 11)),
    ("Someone throws a pair of fair dice with faces 1 to 6 and reports that the first die shows an even number. Knowing "
     "only this, how likely is a combined score of 3?", Fraction(1, 18)),
    ("Condition on the fact that the two dice show different numbers when two fair six-sided cubes are rolled. Find the "
     "probability that their sum equals 2.", Fraction(0)),
]


def row(q, final):
    return {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": q},
                         {"role": "assistant", "content": f"Working:\n.\nFinal: {final}"}]}


def test_every_template_recomputed():
    for q, want in CASES:
        assert V.verify_text(q) == want, q
        assert V.verify_row(row(q, V.fmt(want)))


def test_wrong_answers_rejected():
    for q, want in CASES:
        for bad in {want + Fraction(1, 36), 1 - want if want != Fraction(1, 2) else Fraction(1, 3)}:
            if bad != want:
                assert not V.verify_row(row(q, V.fmt(bad)))


def test_unparseable_prompt_rejected():
    assert V.verify_text("What is the chance of rain?") is None
    assert not V.verify_row(row("What is the chance of rain?", "1/2"))


def test_unknown_condition_or_wording_returns_none_not_an_unconditional_number():
    import verify_prob_text as V
    known = "Someone throws a pair of fair dice with faces 1 to 6 and reports that the first die shows an even number. Knowing only this, how likely is a combined score of 5? State it as a fraction in lowest terms, or 0 or 1."
    assert V.verify_text(known) is not None
    for old, new in (("the first die shows an even number", "the first die shows an odd number"),
                     ("the first die shows an even number", "the second die shows a prime")):
        assert V.verify_text(known.replace(old, new)) is None
    assert V.verify_text("Tell me a story about dice.") is None
    assert V.verify_text("A bag holds some balls. How likely is a red one?") is None
