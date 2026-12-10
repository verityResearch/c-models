"""Twins for a two-dimensional array surviving a state merge.

merge_states rebuilt a joined Array as Array(cells, kind, heap), dropping
its row width, so after any loop-head merge of paths that diverged on a
data-dependent branch every later `m[r][c]` read declined with 'nonlocal
or aliased array' (the two-subscript access requires a row width). The
row width is part of the array's shape: it is now part of the join key
and carried through the join, so the read resolves and each subscript is
still bounds-checked against its own extent.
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


# A 2x3 table read inside a loop whose body also branches on a
# data-dependent value, so the loop head merges two paths that both hold
# the table; the read after the merge must still resolve as a matrix.
MATRIX = '''
int f(int x) {
    int m[2][3];
    for (int i = 0; i < 2; ++i) for (int j = 0; j < 3; ++j) m[i][j] = i * 3 + j;
    int s = ((x % 6) + 6) % 6;
    int hits = 0;
    int total = 0;
    for (int k = 0; k < 4; ++k) {
        int v = (s + k) % 6;
        int r = ROW;
        int c = COL;
        total += m[r][c];
        if (r == 0) hits += 1;
    }
    return total * 10 + hits;
}
'''


def test_matrix_read_after_a_branch_merge_proves():
    code = MATRIX.replace('ROW', 'v / 3').replace('COL', 'v % 3')
    # Each cell is in [0,5], four reads, plus at most four row-0 hits.
    assert bounds(code) == (0, 204)


def test_matrix_row_subscript_is_still_checked_after_the_merge():
    code = MATRIX.replace('ROW', 'v / 2').replace('COL', 'v % 3')  # r in [0,2], 2 rows
    with pytest.raises(state.Overflow, match='array index not proven in bounds'):
        prove(code)


def test_matrix_column_subscript_is_still_checked_after_the_merge():
    code = MATRIX.replace('ROW', 'v / 3').replace('COL', 'v % 4')  # c in [0,3], 3 columns
    with pytest.raises(state.Overflow, match='array index not proven in bounds'):
        prove(code)


def test_one_dimensional_array_merge_is_unchanged():
    code = '''
int f(int x) {
    int a[3]; a[0] = 0; a[1] = 1; a[2] = 2;
    int s = ((x % 3) + 3) % 3;
    int total = 0;
    for (int k = 0; k < 2; ++k) {
        if (s == k) a[1] = 7;
        total += a[s];
    }
    return total;
}
'''
    assert bounds(code) == (0, 9)
