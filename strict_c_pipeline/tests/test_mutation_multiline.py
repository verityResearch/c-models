"""Regression for MUTREGEX (sp Pass-14): the null-check and leak mutators must use a balanced
scan, not a flat `[^)]*`/`[^}]*` regex, so multi-line / nested-paren targets the old patterns
silently MISSED now mutate -- while the _code_mask discipline (strings/comments never touched)
still holds."""
import unittest

from src.generation.mutation import MutationEngine


class TestMutationMultiline(unittest.TestCase):
    def setUp(self):
        self.engine = MutationEngine()

    def test_null_check_multiline_braced_body_mutates(self):
        # The guard body spans multiple lines AND contains a nested `{ }` block; the old
        # `\{[^}]*\}` regex stopped at the first '}' and so failed to match this at all.
        code = (
            "int *f(int n){\n"
            "    int *p = malloc(n);\n"
            "    if (p == NULL) {\n"
            "        if (n > 0) { return 0; }\n"
            "        return 0;\n"
            "    }\n"
            "    return p;\n"
            "}\n"
        )
        buggy = self.engine._mutate_missing_null_check(code)
        self.assertNotEqual(buggy, code)                  # the mutation fired
        self.assertNotIn("== NULL", buggy)                # the whole guard (incl. nested body) is gone
        self.assertIn("int *p = malloc(n);", buggy)       # surrounding code intact

    def test_free_function_result_nested_paren_mutates(self):
        # `free(get_ptr());` has a nested paren; the old `\([^)]*\);` stopped at the first ')'
        # (which is NOT followed by ';') and so never matched -> the leak was not injected.
        code = "void cleanup(void){ free(get_ptr()); }"
        buggy = self.engine._mutate_leak_memory(code)
        self.assertNotEqual(buggy, code)                  # the mutation fired
        self.assertNotIn("free(get_ptr());", buggy)       # the real free statement was dropped

    def test_null_check_in_string_literal_not_mutated(self):
        # `if (p == NULL)` text living inside a string literal is not real code -> must survive.
        code = 'void log_it(void){ printf("if (p == NULL) { panic(); }\\n"); }'
        buggy = self.engine._mutate_missing_null_check(code)
        self.assertEqual(buggy, code)                     # _code_mask discipline holds

    def test_free_in_comment_not_mutated(self):
        # `free(p);` inside a comment is not real code -> must survive.
        code = "void use(int *p){ /* remember to free(p); later */ return; }"
        buggy = self.engine._mutate_leak_memory(code)
        self.assertEqual(buggy, code)                     # _code_mask discipline holds


if __name__ == "__main__":
    unittest.main()
