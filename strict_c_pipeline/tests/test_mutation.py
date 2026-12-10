import unittest
from src.generation.mutation import MutationEngine

class TestMutation(unittest.TestCase):
    def setUp(self):
        self.engine = MutationEngine()

    def test_mutate_off_by_one(self):
        code = "for (int i = 0; i < length; i++)"
        buggy = self.engine._mutate_off_by_one(code)
        self.assertEqual(buggy, "for (int i = 0; i <= length; i++)")

    def test_off_by_one_does_not_corrupt_include_directive(self):
        # The first `<` in real C is usually `#include <stdio.h>`; the mutation must skip
        # preprocessor lines and target the loop comparison, not the include.
        code = "#include <stdio.h>\n#include <stdlib.h>\nint f(int n){ for (int i=0; i < n; i++) {} return 0; }"
        buggy = self.engine._mutate_off_by_one(code)
        self.assertIn("#include <stdio.h>", buggy)        # include intact
        self.assertIn("#include <stdlib.h>", buggy)
        self.assertIn("i <= n", buggy)                    # comparison mutated
        self.assertNotIn("<= stdio", buggy)

    def test_off_by_one_no_comparison_returns_unchanged(self):
        code = "#include <stdio.h>\nint x = 5;"
        self.assertEqual(self.engine._mutate_off_by_one(code), code)

    def test_off_by_one_does_not_corrupt_string_literal(self):
        # A `<` inside a string literal must be untouched; only the real `i < n` loop bound mutates.
        code = 'int f(int n){ printf("a<b\\n"); for (int i=0; i < n; i++) {} return 0; }'
        buggy = self.engine._mutate_off_by_one(code)
        self.assertIn('"a<b\\n"', buggy)                  # string literal intact
        self.assertNotIn("a<= b", buggy)                  # NOT corrupted into printf("a<= b\n")
        self.assertIn("i <= n", buggy)                    # the real comparison was loosened

    def test_off_by_one_skips_left_shift(self):
        # `a << n` is a left-shift, not a comparison: it must NOT become `a <<= n` (a compile error
        # when the LHS is not an lvalue). The off-by-one targets the genuine `a < n` comparison.
        code = "int f(int a,int n){ int x = a << n; if (a < n) return 1; return x; }"
        buggy = self.engine._mutate_off_by_one(code)
        self.assertNotIn("<<=", buggy)                    # shift not turned into compound-assignment
        self.assertIn("a << n", buggy)                    # shift untouched
        self.assertIn("a <= n", buggy)                    # the real comparison was loosened

    def test_off_by_one_only_shift_returns_unchanged(self):
        # No relational comparison at all (only a `<<` shift) -> nothing to loosen -> unchanged,
        # NOT a `<<=` corruption.
        code = "int f(int a,int n){ return a << n; }"
        self.assertEqual(self.engine._mutate_off_by_one(code), code)

    def test_buffer_overflow_nested_paren_malloc_stays_valid(self):
        # malloc(sizeof(int) * n) has a nested paren; the old `[^)]*` capture stopped at the first
        # ')' and produced the syntax error malloc(sizeof(int - 1) * n). The balanced capture must
        # wrap the WHOLE size expression instead.
        code = "int *f(int n){ int *p = malloc(sizeof(int) * n); return p; }"
        buggy = self.engine._mutate_buffer_overflow(code)
        self.assertNotIn("sizeof(int - 1)", buggy)        # not corrupted into a syntax error
        self.assertIn("malloc((sizeof(int) * n) - 1)", buggy)

    def test_buffer_overflow_simple_malloc(self):
        code = "int *f(void){ return malloc(10); }"
        self.assertEqual(self.engine._mutate_buffer_overflow(code), "int *f(void){ return malloc((10) - 1); }")

    def test_buffer_overflow_skips_tiny_literal_one(self):
        # malloc(1) -> malloc((1)-1) == malloc(0), which faults as a NULL-deref, NOT the intended
        # heap-overflow. Skip (return None) so the caller tries another operator.
        code = "int *f(void){ return malloc(1); }"
        self.assertIsNone(self.engine._mutate_buffer_overflow(code))

    def test_buffer_overflow_skips_tiny_literal_zero(self):
        # malloc(0) -> malloc((0)-1) wraps to SIZE_MAX, also not a heap-overflow bug. Skip.
        code = "int *f(void){ return malloc(0); }"
        self.assertIsNone(self.engine._mutate_buffer_overflow(code))

    def test_buffer_overflow_skips_tiny_literal_with_suffix_and_spaces(self):
        code = "int *f(void){ return malloc( 1u ); }"
        self.assertIsNone(self.engine._mutate_buffer_overflow(code))

    def test_buffer_overflow_keeps_real_element_allocation(self):
        # A genuine element allocation (not a 0/1 literal) still mutates.
        code = "int *f(int n){ int *p = malloc(sizeof(int) * n); return p; }"
        self.assertEqual(self.engine._mutate_buffer_overflow(code),
                         "int *f(int n){ int *p = malloc((sizeof(int) * n) - 1); return p; }")

    def test_generate_buggy_pair_tries_another_operator_when_overflow_declines(self):
        # When buffer_overflow declines a tiny malloc(1), the caller must try another operator
        # (off_by_one here) rather than emit a phantom bug or crash on None.
        quad = {
            "topic": "test",
            "code": "int f(int n){ int *p = malloc(1); for(int i=0;i<n;i++){} (void)p; return 0; }",
            "testbench": "int main(void){return 0;}",
        }
        self.engine.mutations = [self.engine._mutate_buffer_overflow, self.engine._mutate_off_by_one]
        buggy = self.engine.generate_buggy_pair(quad)
        self.assertTrue(buggy["is_buggy"])
        self.assertIn("<= n", buggy["code"])        # off_by_one applied (i<n -> i<= n)
        self.assertNotIn("i<n", buggy["code"])
        self.assertIn("malloc(1)", buggy["code"])   # tiny malloc left untouched

    def test_generate_buggy_pair_returns_original_when_only_operator_declines(self):
        quad = {
            "topic": "test",
            "code": "int *f(void){ return malloc(1); }",
            "testbench": "int main(void){return 0;}",
        }
        self.engine.mutations = [self.engine._mutate_buffer_overflow]
        buggy = self.engine.generate_buggy_pair(quad)
        self.assertFalse(buggy.get("is_buggy"))
        self.assertEqual(buggy["code"], quad["code"])

    def test_leak_memory_does_not_corrupt_string(self):
        # "free(x);" inside a string literal is not a real free() -> must not be removed.
        code = 'void use(int *p){ printf("call free(x);"); free(p); }'
        buggy = self.engine._mutate_leak_memory(code)
        self.assertIn('"call free(x);"', buggy)           # string intact
        self.assertNotIn("free(p);", buggy)               # the real free was dropped

    def test_mutate_leak_memory(self):
        code = "malloc(10); free(p); return 0;"
        buggy = self.engine._mutate_leak_memory(code)
        self.assertNotIn("free(p);", buggy)

    def test_off_by_one_reason_is_loop_bound_for_for_loop(self):
        quad = {
            "topic": "t",
            "code": "int f(int n){ int s=0; for(int i=0;i<n;i++){ s+=i; } return s; }",
            "testbench": "int main(void){return 0;}",
        }
        self.engine.mutations = [self.engine._mutate_off_by_one]
        buggy = self.engine.generate_buggy_pair(quad)
        self.assertTrue(buggy["is_buggy"])
        self.assertIn("loop bound", buggy["reasoning"].lower())

    def test_off_by_one_reason_is_loop_bound_for_while_loop(self):
        quad = {
            "topic": "t",
            "code": "int f(int n){ int i=0; while(i<n){ i++; } return i; }",
            "testbench": "int main(void){return 0;}",
        }
        self.engine.mutations = [self.engine._mutate_off_by_one]
        buggy = self.engine.generate_buggy_pair(quad)
        self.assertTrue(buggy["is_buggy"])
        self.assertIn("loop bound", buggy["reasoning"].lower())

    def test_off_by_one_reason_is_generic_for_non_loop_comparison(self):
        # A non-loop `<` (a plain relational comparison) must NOT be labeled a "loop bound"
        # off-by-one -- that bakes a wrong fix-reason into the training data (item 6).
        quad = {
            "topic": "t",
            "code": "int f(int a,int b){ int v = a < b; return v; }",
            "testbench": "int main(void){return 0;}",
        }
        self.engine.mutations = [self.engine._mutate_off_by_one]
        buggy = self.engine.generate_buggy_pair(quad)
        self.assertTrue(buggy["is_buggy"])
        self.assertIn("a <= b", buggy["code"])              # the SAME `<` is still mutated
        reason = buggy["reasoning"].lower()
        self.assertNotIn("loop bound", reason)
        self.assertNotIn("array", reason)
        self.assertGreaterEqual(len(buggy["reasoning"]), 30)  # still substantive
        self.assertNotIn("_mutate", buggy["reasoning"])       # still symbol-free

    def test_generate_buggy_pair(self):
        quad = {
            "topic": "test",
            "code": "int *p = malloc(10); free(p);",
            "testbench": "main(){}"
        }
        # Force a specific mutation for testing
        self.engine.mutations = [self.engine._mutate_leak_memory]
        buggy_quad = self.engine.generate_buggy_pair(quad)
        self.assertTrue(buggy_quad["is_buggy"])
        self.assertNotIn("free(p);", buggy_quad["code"])

if __name__ == '__main__':
    unittest.main()
