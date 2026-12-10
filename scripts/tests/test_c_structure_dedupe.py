import c_structure_dedupe as d

A = {"code": 'int f_1(void) { puts("ab"); return 7; }', "testbench": "int main(void) { return f_1() != 7; }"}


def variant(literal="ab", number="7", name="f_9"):
    return {"code": f'int {name}(void) {{ puts("{literal}"); return {number}; }}', "testbench": f"int main(void) {{ return {name}() != {number}; }}"}


def test_v2_keeps_string_literals_distinct_and_blanks_numbers_and_numbered_names():
    assert d.structure_key(A) == d.structure_key(variant(number="9", name="f_44"))
    assert d.structure_key(A) != d.structure_key(variant(literal="cd"))
    assert d.normalize("char c = 'x'; int a = 3;").count("'x'") == 1


def test_v1_still_collapses_literals_and_keys_are_versioned_separately():
    assert d.structure_key(A, d.V1) == d.structure_key(variant(literal="cd"), d.V1)
    assert d.structure_key(A, d.V1) != d.structure_key(A)
    assert d.KEY_VERSION == "c-structure-v2"
