"""Twins for two-dimensional arrays.

A matrix is stored as one row-major block that remembers its row width. The
width is what lets each subscript be checked against its own extent, so a column
index cannot run past its row into the next one.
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


def test_write_and_read_a_cell():
    assert bounds('int f(int s){ int a[2][3]; a[0][0]=1; a[1][2]=4; return a[1][2]; }') == (4, 4)


def test_rows_do_not_alias_each_other():
    code = 'int f(int s){ int a[2][3]; a[0][0]=1; a[1][0]=9; return a[0][0]; }'
    assert bounds(code) == (1, 1)


def test_nested_loop_fill_and_sum():
    code = ('int f(int s){ int a[2][2]; int t=0;'
            ' for (int i=0;i<2;++i) for (int j=0;j<2;++j) a[i][j]=1;'
            ' for (int i=0;i<2;++i) for (int j=0;j<2;++j) t=t+a[i][j]; return t; }')
    assert bounds(code) == (4, 4)


def test_column_index_cannot_run_into_the_next_row():
    # a[0][3] is inside the flat block but outside its row, so it must decline.
    with pytest.raises(state.Unsupported):
        prove('int f(int s){ int a[2][3]; a[0][0]=1; return a[0][3]; }')


def test_row_index_past_the_extent_declines():
    with pytest.raises(state.Unsupported):
        prove('int f(int s){ int a[2][3]; a[0][0]=1; return a[2][0]; }')


def test_negative_indices_decline():
    with pytest.raises(state.Unsupported):
        prove('int f(int s){ int a[2][3]; a[0][0]=1; return a[0][-1]; }')
    with pytest.raises(state.Unsupported):
        prove('int f(int s){ int a[2][3]; a[0][0]=1; return a[-1][0]; }')


def test_cell_read_before_write_declines():
    with pytest.raises(state.Unsupported):
        prove('int f(int s){ int a[2][3]; a[0][0]=1; return a[1][1]; }')


def test_unproven_index_declines():
    with pytest.raises(state.Unsupported):
        prove('int f(int s){ int a[2][3]; a[0][0]=1; return a[0][s]; }')


def test_row_used_as_a_pointer_declines():
    # A single subscript names a row, which is a pointer to its first element.
    # That is the borrowed-pointer shape and is not modelled here.
    code = ('int f(int s){ int a[2][2]; a[0][0]=1; a[0][1]=0; a[1][0]=0; a[1][1]=0;'
            ' int *r = a[0]; return r[0]; }')
    with pytest.raises(state.Unsupported):
        prove(code)


def test_matrix_initializer_declines():
    with pytest.raises(state.Unsupported):
        prove('int f(int s){ int a[2][2] = {{1,2},{3,4}}; return a[0][0]; }')


def test_one_dimensional_arrays_are_unaffected():
    assert bounds('int f(int s){ int a[3]; a[0]=5; return a[0]; }') == (5, 5)


def test_guarded_sentinel_scan_proves_fixed_extent():
    code = ('int f(int s){ int a[10]; int t=0;'
            ' for (int i=0;i<10;++i) a[i]=i;'
            ' for (int i=0;i<10;++i) t=t+a[i]; return t; }')
    assert bounds(code) == (45, 45)


def test_sentinel_scan_uses_initialized_values_to_bound_index():
    code = ('int f(int s){ int a[10]; int i=0;'
            ' for (int j=0;j<10;++j) a[j]=j;'
            ' while (a[i] < 5) ++i; return a[i]; }')
    assert bounds(code) == (5, 5)
