"""Twins for character storage kinds and integer promotion (plan 3.3).

Character kinds are storage, not arithmetic: every read promotes to int, so a
character value never reaches an arithmetic conversion as a character. These
tests pin that, the two conversion rules that differ by signedness, and the
platform guard on plain char.
"""
from unittest.mock import patch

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


def test_character_parameter_carries_its_declared_domain():
    assert bounds('int f(char c) { return c; }') == (-128, 127)


def test_unsigned_character_parameter_carries_its_own_domain():
    assert bounds('int f(unsigned char c) { return c; }') == (0, 255)


def test_read_of_a_character_promotes_to_int():
    # c + c must be computed in int, not wrapped back into a character.
    assert bounds('int f(char c) { return c + c; }') == (-256, 254)


def test_unsigned_character_conversion_wraps():
    # Conversion to an unsigned character is defined modulo 256.
    assert bounds('int f(int s) { return (unsigned char)300; }') == (44, 44)


def test_signed_character_conversion_outside_the_range_declines():
    # Conversion of an out-of-range value to a signed character kind is
    # implementation-defined, so it declines rather than wrapping.
    with pytest.raises(state.Unsupported):
        prove('int f(int s) { return (signed char)s; }')


def test_character_store_outside_the_portable_range_declines():
    with pytest.raises(state.Unsupported):
        prove('int f(int s) { char c = 0; c = (char)s; return c; }')


def test_plain_char_declines_when_its_signedness_is_not_proven():
    # A model where plain char is not signed must refuse the proof rather than
    # assume the pinned oracle's choice, exactly as the LP64 guard does.
    with patch.object(state, 'PLAIN_CHAR_SIGNED', False):
        state.parsed_functions.cache_clear()
        with pytest.raises(state.Unsupported):
            prove('int f(char c) { return c; }')
    state.parsed_functions.cache_clear()


def test_explicitly_signed_character_is_unaffected_by_the_guard():
    # Only plain char is implementation-defined; the explicit spellings are not.
    with patch.object(state, 'PLAIN_CHAR_SIGNED', False):
        state.parsed_functions.cache_clear()
        assert bounds('int f(signed char c) { return c; }') == (-128, 127)
        assert bounds('int f(unsigned char c) { return c; }') == (0, 255)
    state.parsed_functions.cache_clear()


def test_character_array_cell_keeps_the_portable_range():
    code = ('int f(int s) { char buf[4]; buf[0] = (char)65; buf[1] = (char)66;'
            ' return buf[0] + buf[1]; }')
    assert bounds(code) == (131, 131)


def test_character_heap_cell_read_before_write_declines():
    code = ('int f(int s) { char *p = malloc(4 * sizeof(char)); if (p == 0) return 0;'
            ' int v = p[0]; free(p); return v; }')
    with pytest.raises(state.Unsupported):
        prove(code)


def test_calloc_character_heap_starts_zeroed():
    code = ('int f(int s) { char *p = calloc(4, sizeof(char)); if (p == 0) return 0;'
            ' int v = p[3]; free(p); return v; }')
    assert bounds(code) == (0, 0)
