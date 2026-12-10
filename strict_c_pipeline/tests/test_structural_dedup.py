from src.verification.structural_dedup import candidate_structural_key


def candidate(code):
    return {"instruction": "Return the value.", "code": code,
            "testbench": "int f(void); int main(void) { return f() != 1; }",
            "evidence": "The function returns one."}


def test_formatting_only_c_variants_share_analyzer_key():
    first = candidate("int f(void) { return 1; }")
    second = candidate("int f(void){\n  return 1;\n}")
    second["instruction"] = "  RETURN the value. "
    assert candidate_structural_key(first) == candidate_structural_key(second)


def test_semantically_distinct_c_remains_distinct():
    assert candidate_structural_key(candidate("int f(void){return 1;}")) != \
           candidate_structural_key(candidate("int f(void){return 2;}"))


def test_macro_dependent_c_falls_back_to_exact_content():
    first = candidate("#define VALUE 1\nint f(void){return VALUE;}")
    second = candidate("#define VALUE 1\nint f(void) { return VALUE; }")
    assert candidate_structural_key(first) != candidate_structural_key(second)


def test_structural_key_ignores_includes_comments_and_formatting():
    first = candidate("#include <stddef.h>\n/* note */ int f(void) { return 1; }")
    second = candidate("#include <stddef.h>\nint f(void)\n{\n// note\nreturn 1;\n}")
    assert candidate_structural_key(first) == candidate_structural_key(second)


def test_structural_key_preserves_comment_markers_inside_literals():
    first = candidate('const char *f(void){return "/* one */";}')
    second = candidate('const char *f(void){return "/* two */";}')
    assert candidate_structural_key(first) != candidate_structural_key(second)
