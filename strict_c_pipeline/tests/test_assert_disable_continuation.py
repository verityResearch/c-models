r"""teamwork audit 1.7: the assert-disable static screen must splice C line-continuations (backslash-newline)
before matching, so a `#de\<newline>fine NDEBUG` (which the preprocessor rejoins into `#define NDEBUG`) is
caught -- not only the single-physical-line form. (The runtime __tb_canary backstops this anyway.)"""
from src.verification.engine import _disables_runtime_asserts as d


def test_assert_disable_plain():
    assert d("#define NDEBUG\nint main(){}")


def test_assert_disable_line_continuation():
    assert d("#de\\\nfine NDEBUG\nint main(){}")


def test_assert_disable_undef_continuation():
    assert d("#un\\\ndef assert\nint main(){}")


def test_assert_disable_no_false_positive():
    assert not d("// #define NDEBUG\nint main(){}")
    assert not d("int main(){ assert(1); return 0; }")
