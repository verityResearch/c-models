"""discrimination_strength helper (Strategy 2, iter-3 axis-C; spec §8 of
docs/roadmap/tracks/iter_3_c_corpus_diversity_20260629).

`_distinct_expected_outputs` counts the DISTINCT expected-output values a verified
testbench pins via its asserts -- the graded discrimination_strength the admit gate
emits (un-collapsing verify_testbench_discriminates's binary `discriminates` verdict
into a graded count above the >=2 floor). Decimal + hex literals, comment/string-
stripped, deduped by integer value; non-literal expecteds stay uncounted (the same
residual class as the binary probe's literal bar). For an ADMITTED sample these are
oracle-grounded (the testbench was verified) -- the non-adversarial-sufficient middle
grade per spec §8.
"""
import unittest

from src.verification.engine import _distinct_expected_outputs as deo


class TestDistinctExpectedOutputs(unittest.TestCase):
    def test_counts_distinct_expecteds(self):
        tb = "int main(){ assert(f(0)==2); assert(f(1)==5); assert(f(2)==7); return 0; }"
        self.assertEqual(deo(tb), 3)

    def test_dedupes_repeated_expecteds(self):
        # a near-constant testbench pins only ONE distinct output -> strength 1
        self.assertEqual(deo("assert(f(0)==2); assert(f(1)==2); assert(f(2)==2);"), 1)

    def test_dedupes_hex_and_decimal_by_value(self):
        # 0x10 == 16 -> {16, 3} -> 2 distinct (canonicalized via int(x, 0))
        self.assertEqual(deo("assert(f(0)==0x10); assert(f(1)==16); assert(f(2)==3);"), 2)

    def test_strips_comments(self):
        # the commented-out assert must not be counted
        self.assertEqual(deo("// assert(f(0)==99);\n assert(f(1)==5);"), 1)

    def test_negative_expecteds(self):
        self.assertEqual(deo("assert(f(0)== -5); assert(f(1)==5);"), 2)

    def test_non_literal_expected_uncounted(self):
        # assert(f(x)==g(7)) has a non-literal RHS -> uncounted (documented residual)
        self.assertEqual(deo("assert(f(0)==g(7)); assert(f(1)==5);"), 1)

    def test_typed_cast_expecteds_counted(self):
        # sp 2026-06-29: idiomatic strict-C `(size_t)N` casts were the count-0 parse-miss.
        # The optional-cast skip must still count the literal after the type.
        tb = ("assert(f(3) == (size_t)5); assert(f(42) == (size_t)0); "
              "assert(f(61) == (size_t)7);")
        self.assertEqual(deo(tb), 3)
        # mixed cast + bare, deduped by value: (int)5 and 5 are the same output
        self.assertEqual(deo("assert(f(0)==(int)5); assert(f(1)==5); assert(f(2)==(unsigned)9);"), 2)

    def test_empty_and_no_asserts(self):
        self.assertEqual(deo(""), 0)
        self.assertEqual(deo("int main(){ return 0; }"), 0)


class TestConstantLiteralParse(unittest.TestCase):
    """net-new CRITICAL (validation-methods audit 2026-07-01): octal + SUFFIXED expected literals were dropped
    from the candidate-constant set (_INT_LITERAL trailing word-boundary + int('017',0) ValueError), so an
    input-ignoring constant impl returning e.g. 0xFFU / 0644 for a non-integral signature passed the
    discrimination gate as verified. Every C integer-literal form of the expected value must be captured."""

    def test_suffixed_and_octal_literals_captured(self):
        from src.verification.engine import _testbench_constants as tbc
        self.assertIn("255", tbc("assert(g(x)==0xFFU);", True))   # hex + U suffix
        self.assertIn("100", tbc("assert(g(x)==100L);", True))    # decimal + L
        self.assertIn("7", tbc("assert(g(x)==7u);", True))        # decimal + u
        self.assertIn("420", tbc("assert(g(x)==0644);", True))    # C octal 0644 == 420
        self.assertIn("15", tbc("assert(g(x)==017);", True))      # C octal 017 == 15
        self.assertIn("-3", tbc("assert(g(x)==-3LL);", True))     # negative + LL
        self.assertIn("255", tbc("assert(g(x)==255);", True))     # decimal unaffected

    def test_distinct_counts_octal_and_suffixed(self):
        self.assertEqual(deo("assert(f(0)==0xFFU); assert(f(1)==100L); assert(f(2)==0644);"), 3)


if __name__ == "__main__":
    unittest.main()
