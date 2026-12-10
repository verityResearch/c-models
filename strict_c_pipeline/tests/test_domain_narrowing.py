"""Pass-1 #32: pin _has_explicit_domain_narrowing's paraphrase coverage. This detector routes an F6
forced-edge overflow to tier-(a) (no narrowing -> conviction) vs tier-(b) (narrowing -> quarantine /
skeptical judge). It becomes ADMISSION-load-bearing once the spec_evidence judge consumer lands, so its
positive paraphrase coverage AND its non-match on unqualified safety claims are pinned now -- a regression
that loosened/tightened it would silently shift the tier-(a)/tier-(b) split."""
import unittest

from src.verification.engine import _has_explicit_domain_narrowing as narrows


class TestDomainNarrowingDetector(unittest.TestCase):
    def test_explicit_narrowings_match(self):
        for s in (
            "This is defined only for n < 100.",
            "Valid when x <= INT_MAX.",
            "Precondition: the input is bounded.",
            "The caller ensures n fits in an int.",
            "Assuming n fits within the int type.",
            "Safe as long as n <= INT_MAX.",
            "It requires that n < 46341.",
            "Correct for n where n*n stays in range.",
            "The input must not exceed 46340.",
            "Works for at most 1000 elements.",
            "Accepts no more than 100 items.",
            "Only for values below 50.",
            "Inputs are assumed small (n <= 1000).",
            "Valid input range: 0..100.",
            "Handles the 0..46340 range.",
        ):
            self.assertTrue(narrows(s), f"should detect a domain narrowing: {s!r}")

    def test_unqualified_safety_claims_do_not_match(self):
        for s in (
            "This function is safe.",
            "The code handles the computation correctly.",
            "Returns the square of the input.",
            "The result is computed efficiently in O(1).",
            "See the note described below for details.",   # 'below' without a digit must NOT match
            "",
            None,
        ):
            self.assertFalse(narrows(s), f"unqualified claim should NOT read as narrowing: {s!r}")


if __name__ == "__main__":
    unittest.main()
