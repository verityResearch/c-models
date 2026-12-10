"""Twins for a char array initialized from a string literal.

declare_array only accepted a brace InitList and required an explicit
dimension. Extended to also accept a bare string-literal initializer,
with C11 6.7.9p22's implicit strlen+1 sizing (one slot reserved for the
terminating NUL) when no dimension is given, and to require room for that
NUL slot when a dimension is given explicitly too.
"""
import pytest

from src.verification import forced_edge_state as state
pytestmark = pytest.mark.usefixtures("state_proof_enabled")


def prove(code, name='f'):
    functions = state.parsed_functions(code)
    proof = state.make_proof(functions)
    with state._RecursionLimit():
        return proof.call(name, state.full_domain_arguments(proof, name))


def bounds(code, name='f'):
    value = prove(code, name)
    return (value.low, value.high)


def test_inferred_dimension_reserves_the_nul_slot():
    code = 'int f(int x){static const char s[]="ab";return s[0]+s[1]+s[2];}'
    assert bounds(code) == (195, 195)  # 'a'+'b'+'\\0' == 97+98+0


def test_explicit_dimension_compatible_with_the_literal_proves():
    code = 'int f(int x){static const char s[5]="ab";return s[0]+s[1]+s[4];}'
    assert bounds(code) == (195, 195)  # trailing cells zero-padded


def test_explicit_dimension_too_small_for_the_nul_declines():
    # No room even for the implicit NUL: C11's no-NUL exception (dim ==
    # strlen exactly) is not modeled here, so this declines rather than
    # silently producing a non-NUL-terminated array.
    code = 'int f(int x){char s[2]="ab";return s[0];}'
    with pytest.raises(state.Unsupported):
        prove(code)


def test_mutable_non_static_non_const_array_is_writable():
    code = 'int f(int x){char s[]="ab";s[0]=90;return s[0];}'
    assert bounds(code) == (90, 90)


def test_write_through_static_const_string_array_declines():
    code = 'int f(int x){static const char s[]="ab";s[0]=90;return s[0];}'
    with pytest.raises(state.Unsupported):
        prove(code)


def test_unrecognized_escape_in_the_literal_declines():
    # \x (hex) escapes are outside the checked subset this decoder
    # accepts (matches character_literal's own restriction); fail closed
    # rather than guess a byte value.
    code = r'int f(int x){char s[]="a\x41";return s[0];}'
    with pytest.raises(state.Unsupported):
        prove(code)


def test_octal_escape_in_the_literal_declines():
    code = r'int f(int x){char s[]="a\101";return s[0];}'
    with pytest.raises(state.Unsupported):
        prove(code)


def test_simple_escape_in_the_literal_is_decoded():
    code = r'int f(int x){char s[]="a\n";return s[0]+s[1]+s[2];}'
    assert bounds(code) == (97 + 10, 97 + 10)  # 'a' + '\\n' + '\\0'


def test_plain_int_array_init_list_is_unaffected():
    code = 'int f(int x){int a[3]={1,2,3};return a[1];}'
    assert bounds(code) == (2, 2)
