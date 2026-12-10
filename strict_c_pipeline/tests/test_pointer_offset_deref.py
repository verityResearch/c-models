"""Twins for `*(p + i)`: C11 6.5.2.1 defines `p[i]` as `*(p + i)`, so the
dereference of a name-plus-offset sum reads the same array cell the subscript
form already proves, with the same in-bounds obligation.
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


def test_offset_dereference_reads_the_exact_cell():
    code = '''
int f(int x) {
    int vals[4];
    for (size_t k = 0; k < 4; ++k) vals[k] = (int)k + 1;
    const int *p = vals;
    int total = 0;
    for (size_t i = 0; i < 4; ++i) total += *(p + i);
    return total;
}
'''
    assert bounds(code) == (10, 10)


def test_offset_dereference_from_an_advanced_pointer():
    code = '''
int f(int x) {
    int vals[4];
    for (size_t k = 0; k < 4; ++k) vals[k] = (int)k * 10;
    const int *p = vals + 1;
    return *(p + 2);
}
'''
    assert bounds(code) == (30, 30)


def test_unproven_offset_is_refused_as_an_index():
    code = '''
int f(int x) {
    int vals[4];
    for (size_t k = 0; k < 4; ++k) vals[k] = (int)k;
    const int *p = vals;
    return *(p + x);
}
'''
    with pytest.raises(state.Overflow, match='array index not proven in bounds'):
        prove(code)


def test_offset_before_the_name_still_declines():
    code = '''
int f(int x) {
    int vals[4];
    for (size_t k = 0; k < 4; ++k) vals[k] = (int)k;
    const int *p = vals;
    size_t i = 1;
    return *(i + p);
}
'''
    with pytest.raises(state.Unsupported):
        prove(code)
