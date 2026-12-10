"""Pointer cells, realloc and condition-position helpers: positives and refutations.

A `T **` parameter bound to `&buffer` mirrors the caller's block; `*p` reads
it, `(*p)[i]` indexes it and `*p = grown` rebinds it. `realloc` keeps the
initialized prefix and retires the old block. A helper called inside an `if`
condition runs through the effect interpreter before the test.
"""
import pytest
from src.verification import forced_edge_state as state
pytestmark = pytest.mark.usefixtures("state_proof_enabled")


def prove(code, name='f'):
    functions = state.parsed_functions(code)
    proof = state.make_proof(functions)
    with state._RecursionLimit():
        value = proof.call(name, state.full_domain_arguments(proof, name))
    return value.low, value.high


def declines(code, message, name='f'):
    with pytest.raises(state.Unsupported, match=message):
        prove(code, name)


PUSH = ('static int push(int **buf, size_t *len, size_t *cap, int v) {'
        ' if (*len == *cap) { size_t nc = (*cap == 0) ? 1 : *cap * 2;'
        ' int *g = realloc(*buf, nc * sizeof(int)); if (g == 0) return 0;'
        ' *buf = g; *cap = nc; } (*buf)[*len] = v; ++(*len); return 1; } ')
GROW = ('static int grow(int **b) { int *n = realloc(*b, 3 * sizeof(int));'
        ' if (n == 0) return 0; *b = n; return 1; } ')
ONE = 'int *buf = malloc(sizeof(int)); if (buf == 0) return -1; buf[0] = 1; '


# --- positives -------------------------------------------------------------

def test_push_without_growth():
    assert prove(PUSH + 'int f(int s) { size_t cap = 2; size_t len = 0;'
                 ' int *buf = malloc(cap * sizeof(int)); if (buf == 0) return -1;'
                 ' if (!push(&buf, &len, &cap, 7)) { free(buf); return -1; }'
                 ' int t = buf[0]; free(buf); return t; }') == (-1, 7)


def test_push_forcing_reallocation_keeps_prefix():
    assert prove(PUSH + 'int f(int s) { size_t cap = 1; size_t len = 0;'
                 ' int *buf = malloc(cap * sizeof(int)); if (buf == 0) return -1;'
                 ' if (!push(&buf, &len, &cap, 5)) { free(buf); return -1; }'
                 ' if (!push(&buf, &len, &cap, 6)) { free(buf); return -1; }'
                 ' int t = buf[0] + buf[1]; free(buf); return t; }') == (-1, 11)


def test_pushes_in_a_loop_double_capacity():
    assert prove(PUSH + 'int f(int s) { size_t cap = 1; size_t len = 0;'
                 ' int *buf = malloc(cap * sizeof(int)); if (buf == 0) return -1;'
                 ' for (int i = 0; i < 5; ++i) { if (!push(&buf, &len, &cap, i)) { free(buf); return -1; } }'
                 ' int t = buf[0] + buf[4]; free(buf); return t; }') == (-1, 4)


def test_reallocation_null_path_keeps_the_old_block():
    assert prove('static int g(int **b) { int *n = realloc(*b, 4 * sizeof(int));'
                 ' if (n == 0) return (*b)[0]; *b = n; return 9; }'
                 ' int f(int s) { ' + ONE + 'int k = g(&buf); free(buf); return k; }') == (-1, 9)


def test_direct_shrink_keeps_prefix():
    assert prove('int f(int s) { int *a = malloc(4 * sizeof(int)); if (a == 0) return -1;'
                 ' a[0] = 3; a[1] = 4; int *b = realloc(a, sizeof(int));'
                 ' if (b == 0) { free(a); return -1; } int t = b[0]; free(b); return t; }') == (-1, 3)


def test_caller_reads_prefix_after_growth():
    assert prove(GROW + 'int f(int s) { ' + ONE +
                 'if (!grow(&buf)) { free(buf); return -1; } int t = buf[0]; free(buf); return t; }') == (-1, 1)


def test_element_write_through_const_pointer_to_pointer():
    assert prove('static int g(int *const *b) { (*b)[0] = 2; return 0; }'
                 ' int f(int s) { ' + ONE + 'int k = g(&buf); int t = buf[0]; free(buf); return k + t; }') == (-1, 2)


def test_helper_left_of_short_circuit():
    assert prove(GROW + 'int f(int s) { ' + ONE +
                 'if (grow(&buf) && s > 0) { int t = buf[0]; free(buf); return t; } free(buf); return 0; }') == (-1, 1)


def test_helper_compared_with_a_constant():
    assert prove(GROW + 'int f(int s) { ' + ONE +
                 'if (grow(&buf) == 1) { int t = buf[0]; free(buf); return t; } free(buf); return 0; }') == (-1, 1)


# --- refutations -------------------------------------------------------------

def test_use_after_reallocation_declines():
    declines('static int g(int **b) { int *n = realloc(*b, 4 * sizeof(int)); if (n == 0) return 0;'
             ' int old = (*b)[0]; *b = n; return old; }'
             ' int f(int s) { ' + ONE + 'int k = g(&buf); free(buf); return k; }', 'aliased array')


def test_stale_local_after_rebinding_declines():
    declines('static int g(int **b) { int *n = realloc(*b, 4 * sizeof(int)); if (n == 0) return 0;'
             ' *b = n; n[0] = 2; return 1; }'
             ' int f(int s) { ' + ONE + 'int k = g(&buf); free(buf); return k; }', 'aliased array')


def test_read_past_initialized_prefix_declines():
    declines('static int g(int **b) { int *n = realloc(*b, 4 * sizeof(int)); if (n == 0) return 0;'
             ' *b = n; return (*b)[3]; }'
             ' int f(int s) { ' + ONE + 'int k = g(&buf); free(buf); return k; }', 'uninitialized')


def test_caller_reads_indeterminate_tail_declines():
    declines(GROW + 'int f(int s) { ' + ONE +
             'if (!grow(&buf)) { free(buf); return -1; } int t = buf[2]; free(buf); return t; }', 'uninitialized')


def test_double_free_after_reallocation_declines():
    declines('int f(int s) { int *a = malloc(sizeof(int)); if (a == 0) return -1;'
             ' int *b = realloc(a, 2 * sizeof(int)); if (b == 0) { free(a); return -1; }'
             ' free(a); free(b); return 0; }', 'invalid free')


def test_shrink_then_read_truncated_cell_declines():
    declines('int f(int s) { int *a = malloc(4 * sizeof(int)); if (a == 0) return -1;'
             ' a[0] = 3; a[1] = 4; int *b = realloc(a, sizeof(int));'
             ' if (b == 0) { free(a); return -1; } int t = b[1]; free(b); return t; }', 'not proven in bounds')


def test_leaked_old_block_on_null_path_declines():
    declines('int f(int s) { int *a = malloc(sizeof(int)); if (a == 0) return -1;'
             ' int *b = realloc(a, 2 * sizeof(int)); if (b == 0) return -1; free(b); return 0; }',
             'without cleanup')


def test_write_without_growth_out_of_bounds_declines():
    declines('static int g(int **b, size_t n) { (*b)[n] = 1; return 0; }'
             ' int f(int s) { ' + ONE + 'int k = g(&buf, 1); free(buf); return k; }', 'not proven in bounds')


def test_rebinding_through_const_cell_declines():
    declines('static int g(int *const *b) { int *n = realloc(*b, 2 * sizeof(int)); if (n == 0) return 0;'
             ' *b = n; return 1; }'
             ' int f(int s) { ' + ONE + 'int k = g(&buf); free(buf); return k; }', 'const pointer cell')


def test_element_write_through_const_element_cell_declines():
    declines('static int g(const int **b) { (*b)[0] = 1; return 0; }'
             ' int f(int s) { ' + ONE + 'int k = g(&buf); free(buf); return k; }', 'const array parameter')


def test_free_through_cell_declines():
    declines('static int g(int **b) { free(*b); return 0; }'
             ' int f(int s) { ' + ONE + 'int k = g(&buf); free(buf); return k; }', 'deallocation')


def test_same_block_bound_twice_declines():
    declines('static int g(int **b, int *c) { c[0] = 1; return 0; }'
             ' int f(int s) { ' + ONE + 'int k = g(&buf, buf); free(buf); return k; }', 'aliased array parameter')


def test_helper_right_of_short_circuit_declines():
    declines(GROW + 'int f(int s) { ' + ONE +
             'if (s > 0 && grow(&buf)) { free(buf); return 1; } free(buf); return 0; }', 'nested too deeply')


def test_unsequenced_read_beside_helper_declines():
    declines('static int h(int **b, size_t *n) { *n = *n + 1; return 1; }'
             ' int f(int s) { ' + ONE + 'size_t n = 0;'
             ' if (h(&buf, &n) == n) { free(buf); return 1; } free(buf); return 0; }', 'unsequenced')


def test_two_helpers_in_one_condition_decline():
    declines(GROW + 'int f(int s) { ' + ONE +
             'if (grow(&buf) + grow(&buf)) { free(buf); return 1; } free(buf); return 0; }', 'several effect calls')


def test_helper_calling_unknown_function_declines():
    declines('int q(int); static int g(int **b) { (*b)[0] = q(1); return 0; }'
             ' int f(int s) { ' + ONE + 'int k = g(&buf); free(buf); return k; }', 'prototypes')


def test_reallocation_of_a_local_array_declines():
    declines('int f(int s) { int a[2] = {1, 2}; int *b = realloc(a, 4 * sizeof(int));'
             ' if (b == 0) return -1; free(b); return 0; }', 'not a whole heap block')


def test_reallocation_of_an_offset_pointer_declines():
    declines('int f(int s) { int *a = malloc(2 * sizeof(int)); if (a == 0) return -1;'
             ' int *b = realloc(a + 1, 4 * sizeof(int)); if (b == 0) { free(a); return -1; } free(b); return 0; }',
             'realloc')
