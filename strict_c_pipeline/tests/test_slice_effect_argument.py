"""Twins for passing a slice at a NON-CONSTANT offset to an array-effect
helper: `int *reg = tile + (size_t)r * (size_t)lanes;` then
`hsum(reg, lanes, mod)`.

array_effect_declaration has two ways to bind a pointer parameter. The
fast path takes an argument that is simply the name of an array in this
frame and binds that array. The shared-borrow path binds each borrowed
buffer once and gives every parameter a slice into it, which is what lets
`begin` and `end` into one buffer observe each other's writes.

The choice between them keyed on the offset being non-zero, so a slice at
offset zero fell to the fast path, which cannot bind a slice, and declined
with 'unsupported or aliased array parameter'. A loop's first iteration
produces exactly that: `base + i * stride` with `i` at zero. The choice now
keys on whether the argument IS an array name, so any slice takes the
shared-borrow path whatever its offset.

Nothing about the shared-borrow path itself changes; the disjointness,
const and element-width obligations below are the existing ones.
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


SUM = '''
static int sum2(const int *d, int n) {
    int a = 0;
    for (int i = 0; i < n; ++i) a += d[i];
    return a;
}
'''


def test_slice_at_a_loop_variable_offset_proves():
    code = SUM + '''
int f(int x) {
    int t[6];
    for (int i = 0; i < 6; ++i) t[i] = (x % 5) + i;
    int acc = 0;
    for (int q = 0; q < 2; ++q) {
        int *r = t + q * 3;
        int v = sum2(r, 3);
        acc += v;
    }
    return acc;
}
'''
    assert bounds(code) == (-9, 39)


def test_the_same_slice_over_a_heap_block_proves():
    code = SUM + '''
int f(int x) {
    int *t = malloc(6 * sizeof *t);
    if (t == 0) return -1;
    for (int i = 0; i < 6; ++i) t[i] = (x % 5) + i;
    int acc = 0;
    for (int q = 0; q < 2; ++q) {
        int *r = t + q * 3;
        int v = sum2(r, 3);
        acc += v;
    }
    free(t);
    return acc;
}
'''
    assert bounds(code) == (-9, 39)


def test_a_zero_offset_slice_reads_the_same_cells_as_the_array_name():
    sliced = SUM + '''
int f(int x) {
    int t[3];
    for (int i = 0; i < 3; ++i) t[i] = (x % 5) + i;
    int *r = t + 0;
    return sum2(r, 3);
}
'''
    named = SUM + '''
int f(int x) {
    int t[3];
    for (int i = 0; i < 3; ++i) t[i] = (x % 5) + i;
    return sum2(t, 3);
}
'''
    assert bounds(sliced) == bounds(named) == (-9, 15)


def test_constant_offset_and_bare_name_are_unchanged():
    constant = SUM + '''
int f(int x) {
    int t[6];
    for (int i = 0; i < 6; ++i) t[i] = (x % 5) + i;
    int *r = t + 3;
    return sum2(r, 3);
}
'''
    assert bounds(constant) == (0, 24)


def test_a_write_through_a_slice_reaches_the_caller_at_that_offset():
    code = '''
static void fill(int *d, int n) { for (int i = 0; i < n; ++i) d[i] = 7; }
int f(int x) {
    int t[6];
    for (int i = 0; i < 6; ++i) t[i] = 0;
    int *r = t + 3;
    fill(r, 3);
    return t[0] * 100 + t[3];
}
'''
    # The helper writes the second half only: t[0] stays 0, t[3] becomes 7.
    assert bounds(code) == (7, 7)


def test_a_write_through_a_const_slice_still_declines():
    code = '''
static void fill(const int *d, int n) { for (int i = 0; i < n; ++i) ((int *)d)[i] = 7; }
int f(int x) {
    int t[6];
    for (int i = 0; i < 6; ++i) t[i] = 0;
    int *r = t + 3;
    fill(r, 3);
    return t[3];
}
'''
    with pytest.raises(state.Unsupported):
        prove(code)


def test_a_slice_past_the_end_declines():
    code = SUM + '''
int f(int x) {
    int t[6];
    for (int i = 0; i < 6; ++i) t[i] = (x % 5) + i;
    int *r = t + 4;
    return sum2(r, 3);
}
'''
    with pytest.raises((state.Unsupported, state.Overflow)):
        prove(code)


def test_two_slices_into_one_buffer_still_observe_each_other():
    # The shape the shared-borrow path exists for, unchanged by the
    # widened entry condition.
    code = '''
static int begin_end(int *b, int *e) { b[0] = 5; return e[0]; }
int f(int x) {
    int t[4];
    for (int i = 0; i < 4; ++i) t[i] = 0;
    int *b = t + 0;
    int *e = t + 0;
    return begin_end(b, e);
}
'''
    assert bounds(code) == (5, 5)
