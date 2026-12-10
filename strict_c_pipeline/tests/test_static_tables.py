"""Twins for block-scope static const tables (plan, array declarations).

A block-scope `static const` array is a constant table. Its storage outlives the
call, but const means the value cannot change between calls, so modelling it
fresh on each entry is exact. A static that is not const would carry mutations
across calls and must stay refused.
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


def test_constant_table_is_read():
    assert bounds('int f(int s){ static const int t[3] = {4,5,6}; return t[1]; }') == (5, 5)


def test_constant_character_table_is_read():
    code = 'int f(int s){ static const char a[4] = {65,66,67,0}; return a[2]; }'
    assert bounds(code) == (67, 67)


def test_constant_table_indexed_by_a_proven_range():
    code = ('int f(int s){ static const int t[4] = {1,2,3,4}; int acc = 0;'
            ' for (int i = 0; i < 4; ++i) acc = acc + t[i]; return acc; }')
    assert bounds(code) == (10, 10)


def test_write_to_a_constant_table_declines():
    code = 'int f(int s){ static const int t[3] = {4,5,6}; t[0] = 9; return t[0]; }'
    with pytest.raises(state.Unsupported):
        prove(code)


def test_static_without_const_declines():
    # A mutable static carries its value between calls, which this model does
    # not track, so it must stay refused.
    code = 'int f(int s){ static int t[3] = {4,5,6}; return t[1]; }'
    with pytest.raises(state.Unsupported):
        prove(code)


def test_index_past_a_constant_table_declines():
    code = 'int f(int s){ static const int t[3] = {4,5,6}; return t[3]; }'
    with pytest.raises(state.Unsupported):
        prove(code)


def test_unproven_index_into_a_constant_table_declines():
    code = 'int f(int s){ static const int t[3] = {4,5,6}; return t[s]; }'
    with pytest.raises(state.Unsupported):
        prove(code)


def test_constant_table_without_an_initializer_abstains_conservatively():
    # C zero-initializes a static, so t[2] is 0. This model does not fill those
    # cells and therefore declines instead: incomplete, not unsound.
    code = 'int f(int s){ static const int t[3]; return t[2]; }'
    with pytest.raises(state.Unsupported):
        prove(code)
