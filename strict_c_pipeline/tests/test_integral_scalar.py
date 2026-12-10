"""Regression test for INTREGEX (orchestrator/Sentinel audit, yield-loss MED).

`_INTEGRAL_KW`'s old alternation only listed the bare integral keywords + `size_t`. The
`\\b` word-boundaries meant fixed-width stdint types never matched -- in "uint32_t" the
substring "int" is preceded by 'u', so there is no word boundary and `_is_integral_scalar`
returned False. Consequence: a function with an intN_t param/return went inconclusive at the
discrimination probe and was false-rejected as `unprobeable_target`, silently dropping valid
strict-C samples (stdint types are idiomatic). This test pins that stdint families now match
while a user typedef ending in `_t` (node_t) and float/double/void/pointer still do not.
"""
import unittest

from src.verification.engine import _is_integral_scalar


class TestIsIntegralScalar(unittest.TestCase):
    def test_stdint_families_are_integral(self):
        for t in ("uint32_t", "int64_t", "uint8_t", "int16_t", "uint_least32_t",
                  "int_least16_t", "int_fast8_t", "uint_fast64_t", "intptr_t",
                  "uintptr_t", "intmax_t", "uintmax_t", "ptrdiff_t", "size_t", "ssize_t"):
            self.assertTrue(_is_integral_scalar(t), f"stdint type should be integral: {t}")

    def test_bare_keywords_still_match(self):
        for t in ("int", "char", "long", "short", "unsigned", "signed", "_Bool",
                  "unsigned int", "long long", "signed char", "const int"):
            self.assertTrue(_is_integral_scalar(t), f"bare keyword should be integral: {t}")

    def test_non_integral_types_rejected(self):
        for t in ("float", "double", "void", "node_t", "mystruct_t",
                  "struct Foo", "union U", "enum E"):
            self.assertFalse(_is_integral_scalar(t), f"should NOT be integral: {t}")

    def test_pointer_handling_not_broken(self):
        # Pointers/arrays are excluded by the '*'/'[' guard, even integral element types.
        for t in ("char *", "int *", "uint32_t *", "int []"):
            self.assertFalse(_is_integral_scalar(t), f"pointer/array should NOT be integral: {t}")


if __name__ == "__main__":
    unittest.main()
