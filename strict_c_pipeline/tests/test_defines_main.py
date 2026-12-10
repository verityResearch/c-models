import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # strict_c_pipeline/
from src.verification.engine import _defines_main


def test_real_main_definition_is_detected():
    assert _defines_main("int main(void){ return 0; }")
    assert _defines_main("int\nmain ( int argc, char **argv )\n{\n return 0; }")


def test_main_in_comments_and_strings_is_ignored():
    # These must NOT count as defining main -- otherwise a valid library sample whose
    # comment/string merely mentions main() is wrongly rejected as a contract violation.
    assert not _defines_main("// int main(void){ return 0; }\nint add(int a){return a;}")
    assert not _defines_main("/* example: int main(void){} */ int add(int a){return a;}")
    assert not _defines_main('const char *s = "int main(void){ return 0; }"; int f(void){return 0;}')


def test_no_main_and_prototype_not_flagged():
    assert not _defines_main("int add(int a, int b){ return a + b; }")
    assert not _defines_main("int main(void);")           # prototype, not a definition
    assert not _defines_main("x = main();")               # a call, not a definition
