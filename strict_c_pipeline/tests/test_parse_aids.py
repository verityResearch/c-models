"""Refutation twins for the LP64 fixed-width parsing aids (plan 1.1).

The aids let the analyzer read a fixed-width name, so each test pins the boundary
of that permission: a modelled width resolves to its LP64 target, an unmodelled
one still declines, and candidate code cannot redefine an aid to move a proven
width underneath the analyzer.

A fixed-width *root parameter* is a separate permission (a complete declared
domain for unsigned roots, plan 1.3); these tests keep the aids on internal
declarations so 1.1 is measured on its own.
"""
import pytest
from pycparser.plyparser import ParseError

from src.verification import forced_edge_state as state
pytestmark = pytest.mark.usefixtures("state_proof_enabled")


def prove(code, name):
    functions = state.parsed_functions(code)
    proof = state.make_proof(functions)
    with state._RecursionLimit():
        return proof.call(name, state.full_domain_arguments(proof, name))


def test_modelled_fixed_width_resolves_to_its_lp64_target():
    code = 'int f(int seed) { uint32_t v = (uint32_t)seed; return (int)(v >> 24); }'
    value = prove(code, 'f')
    assert value.kind == 'int'
    assert (value.low, value.high) == (0, 255)


def test_signed_fixed_width_carries_the_int_domain():
    code = 'int f(int seed) { int32_t v = seed / 2; return v; }'
    value = prove(code, 'f')
    assert value.kind == 'int'
    assert (value.low, value.high) == (-(1 << 30), (1 << 30) - 1)


def test_aid_names_resolve_through_the_alias_table():
    functions = state.parsed_functions('int f(int v) { return v; }')
    assert functions.aliases['uint32_t'] == 'unsigned int'
    assert functions.aliases['int64_t'] == 'long'
    assert functions.aliases['uintptr_t'] == 'unsigned long'
    # size_t keeps its dedicated handling in type_names and is not an alias.
    assert 'size_t' not in functions.aliases


def test_aid_declarations_are_not_mistaken_for_candidate_functions():
    functions = state.parsed_functions('int f(int v) { return v; }')
    assert set(functions) == {'f'}


def test_unmodelled_width_is_declined_not_guessed():
    # uint16_t is deliberately not declared: no modelled width exists for it, so
    # the candidate declines at the parse boundary rather than borrowing a
    # neighbouring type's range.
    with pytest.raises(ParseError):
        state.parsed_functions('int f(int seed) { uint16_t v = 0; return v; }')


def test_candidate_cannot_redefine_an_aid_name():
    # Redefining a reserved width would move a proven domain underneath the
    # analyzer, so the declaration is refused.
    code = 'typedef unsigned char uint32_t;\nint f(int v) { return v; }'
    with pytest.raises(state.Unsupported):
        state.parsed_functions(code)


def test_byte_width_alias_narrows_through_its_character_kind():
    # int8_t/uint8_t resolve to character kinds. Once those are carried (plan
    # 3.3) the alias must narrow like the kind it names: a uint8_t store keeps
    # the 0..255 domain, so the caller's range cannot escape through it.
    code = 'int f(int seed) { uint8_t b = (uint8_t)seed; return (int)b; }'
    value = prove(code, 'f')
    assert (value.low, value.high) == (0, 255)


def test_signed_byte_width_alias_keeps_its_own_domain():
    code = 'int f(int seed) { int8_t b = (int8_t)100; return (int)b; }'
    value = prove(code, 'f')
    assert (value.low, value.high) == (100, 100)


def test_signed_narrowing_outside_the_byte_range_declines():
    # Converting an out-of-range value to a signed character kind is
    # implementation-defined, so it declines rather than wrapping.
    code = 'int f(int seed) { int8_t b = (int8_t)seed; return (int)b; }'
    with pytest.raises(state.Unsupported):
        prove(code, 'f')
