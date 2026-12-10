"""Pass-1 #31: thought_gate.verify_thought (the English deterministic reasoning gate) must FAIL CLOSED
on short / empty / non-text traces. The C-side analog (strict_c verify_reasoning) is covered; this pins
the English side so a regression that loosens the gate can't pass silently."""
import unittest

import pytest

from src.verification.thought_gate import verify_thought


@pytest.mark.parametrize("trace", [
    "From the premise P and Q, conjunction elimination yields the required P.",
    "From the separate premises P and Q, conjunction introduction yields P and Q.",
    "From the premise P, disjunction introduction yields the conclusion P or Q.",
    "From P or Q and the two cases each yielding R, disjunction elimination yields R.",
])
def test_named_natural_deduction_rules_are_citations(trace):
    result = verify_thought(trace, require_citation=True)
    assert result["passed"], result["errors"]
    assert result["citations"]


@pytest.mark.parametrize("phrase", [
    "conjunction", "disjunction", "introduction", "elimination",
    "conjunction eliminationist", "disjunction introductions",
])
def test_generic_or_partial_rule_names_are_not_citations(phrase):
    trace = f"The discussion mentions {phrase} but supplies no named formal inference rule."
    assert not verify_thought(trace, require_citation=True)["passed"]


class TestVerifyThoughtFailClosed(unittest.TestCase):
    def test_non_text_type_fails_closed(self):
        for bad in (123, 4.5, None, object()):
            r = verify_thought(bad)
            self.assertFalse(r["passed"], f"{bad!r} should not pass the gate")
            self.assertTrue(r["errors"], "a fail-closed reject must name a reason")

    def test_empty_and_too_short_fail_closed(self):
        for short in ("", "   ", "too short"):
            self.assertFalse(verify_thought(short)["passed"], f"{short!r} should not pass")

    def test_reserved_tags_do_not_inflate_substance(self):
        self.assertFalse(
            verify_thought("<think>a b c d e f</think>")["passed"])
        self.assertFalse(
            verify_thought("<thought>a b c d e f</thought>")["passed"])

    def test_substantive_trace_passes(self):
        good = ("All humans are mortal; Socrates is human; therefore by modus ponens Socrates is mortal, "
                "which follows as a valid deductive inference over the stated premises.")
        self.assertTrue(verify_thought(good)["passed"])

    def test_require_citation_fails_without_formal_marker(self):
        # Substantive length but no FOL/NIST/inference-rule marker -> fail closed when citation required.
        good_no_cite = ("The number is large and the result keeps growing as we add more terms together, "
                        "so the running sum becomes very big indeed over many repeated additions of values.")
        self.assertTrue(verify_thought(good_no_cite)["passed"])                       # substance ok
        self.assertFalse(verify_thought(good_no_cite, require_citation=True)["passed"])  # citation gate bites


if __name__ == "__main__":
    unittest.main()


def test_logic_citation_accepts_plural_forms():
    """teamwork audit 1.4: plural citation forms must not be false-rejected (yield-loss)."""
    from src.verification.thought_gate import _LOGIC_CITATION as R
    for plural in ["two syllogisms", "the universal quantifiers", "these tautologies",
                   "the contrapositives", "biconditionals here"]:
        assert R.search(plural), f"plural citation missed: {plural!r}"
    assert R.search("one syllogism") and R.search("a tautology")  # singular still matches
