"""Twins for C character constants (plan 3.3 follow-on).

A character constant has type int, so decoding one must yield an int-typed
value. Only the basic execution character set and the simple escapes are
decoded; a numeric escape can name a value outside that set, so it declines.
"""
import pytest

from src.verification import forced_edge_state as state
pytestmark = pytest.mark.usefixtures("state_proof_enabled")

QUOTE = chr(39)
BACKSLASH = chr(92)


def lit(body):
    return QUOTE + body + QUOTE


def prove(code, name='f'):
    functions = state.parsed_functions(code)
    proof = state.make_proof(functions)
    with state._RecursionLimit():
        return proof.call(name, state.full_domain_arguments(proof, name))


def bounds(code, name='f'):
    value = prove(code, name)
    return (value.low, value.high)


def test_ordinary_character_constant():
    assert bounds('int f(int s) { return ' + lit('A') + '; }') == (65, 65)


def test_nul_escape():
    assert bounds('int f(int s) { return ' + lit(BACKSLASH + '0') + '; }') == (0, 0)


def test_newline_escape():
    assert bounds('int f(int s) { return ' + lit(BACKSLASH + 'n') + '; }') == (10, 10)


def test_backslash_escape():
    assert bounds('int f(int s) { return ' + lit(BACKSLASH + BACKSLASH) + '; }') == (92, 92)


def test_character_constant_has_int_type():
    # Adding two character constants stays in int rather than narrowing.
    code = 'int f(int s) { return ' + lit('A') + ' + ' + lit('A') + '; }'
    assert bounds(code) == (130, 130)


def test_character_constant_compares_against_a_stored_character():
    code = ('int f(int s) { char b[2]; b[0] = (char)65; b[1] = (char)0;'
            ' if (b[1] == ' + lit(BACKSLASH + '0') + ') return 1; return 0; }')
    assert bounds(code) == (1, 1)


def test_hex_escape_declines():
    # A numeric escape can name a value outside the basic execution character
    # set, so it is not decoded here.
    with pytest.raises(state.Unsupported):
        prove('int f(int s) { return ' + lit(BACKSLASH + 'x41') + '; }')


def test_octal_escape_declines():
    with pytest.raises(state.Unsupported):
        prove('int f(int s) { return ' + lit(BACKSLASH + '101') + '; }')


def test_string_literal_still_declines():
    with pytest.raises(state.Unsupported):
        prove('int f(int s) { const char *p = "abc"; return p[0]; }')


def test_decoder_rejects_multicharacter_and_unknown_escapes():
    assert state.character_literal(lit('ab')) is None
    assert state.character_literal(lit(BACKSLASH + 'z')) is None
    assert state.character_literal(lit(BACKSLASH + 'x41')) is None
    assert state.character_literal('A') is None
