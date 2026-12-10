"""Refutation twins for calloc and element-width allocation (plan 2.1, 2.2).

Two permissions widen here: calloc is recognised, and a heap element may be any
scalar kind this model carries rather than int alone. Each test pins one edge of
that, so an allocation whose extent or element type is not established still
declines instead of producing cells.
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


def test_calloc_cells_start_defined():
    # calloc zeroes its storage, so a read before any write is defined.
    code = ('int f(int s){ int *p = calloc(4, sizeof(int)); if (p == 0) return 0;'
            ' int v = p[3]; free(p); return v; }')
    assert bounds(code) == (0, 0)


def test_malloc_cells_stay_indeterminate():
    # malloc leaves storage indeterminate, so the same read must decline.
    code = ('int f(int s){ int *p = malloc(4 * sizeof(int)); if (p == 0) return 0;'
            ' int v = p[3]; free(p); return v; }')
    with pytest.raises(state.Unsupported):
        prove(code)


def test_calloc_write_then_read():
    code = ('int f(int s){ long *p = calloc(3, sizeof(long)); if (p == 0) return 0;'
            ' p[1] = 7; int v = (int)(p[1] + p[2]); free(p); return v; }')
    # The null path returns 0, so the joined result spans both outcomes.
    assert bounds(code) == (0, 7)


def test_unsigned_element_width_is_used():
    code = ('int f(int s){ unsigned *p = calloc(2, sizeof(unsigned)); if (p == 0) return 0;'
            ' int v = (int)(p[1]); free(p); return v; }')
    assert bounds(code) == (0, 0)


def test_allocation_failure_path_is_kept():
    # The null result remains a distinct outcome; dereferencing it is not proved.
    code = 'int f(int s){ int *p = calloc(2, sizeof(int)); return p[0]; }'
    with pytest.raises(state.Unsupported):
        prove(code)


def test_index_past_the_extent_declines():
    code = ('int f(int s){ int *p = calloc(2, sizeof(int)); if (p == 0) return 0;'
            ' int v = p[2]; free(p); return v; }')
    with pytest.raises(state.Unsupported):
        prove(code)


def test_nonconstant_count_declines():
    code = ('int f(int s){ int n = s & 7; int *p = calloc(n, sizeof(int));'
            ' if (p == 0) return 0; int v = p[0]; free(p); return v; }')
    with pytest.raises(state.Unsupported):
        prove(code)


def test_byte_total_not_a_multiple_of_the_element_declines():
    code = ('int f(int s){ int *p = malloc(7); if (p == 0) return 0;'
            ' int v = p[0]; free(p); return v; }')
    with pytest.raises(state.Unsupported):
        prove(code)


def test_extent_beyond_the_cap_declines():
    code = ('int f(int s){ int *p = calloc(100000, sizeof(int)); if (p == 0) return 0;'
            ' int v = p[0]; free(p); return v; }')
    with pytest.raises(state.Unsupported):
        prove(code)


def test_zero_sized_allocation_declines():
    code = ('int f(int s){ int *p = calloc(0, sizeof(int)); if (p == 0) return 0;'
            ' free(p); return 0; }')
    with pytest.raises(state.Unsupported):
        prove(code)


def test_shadowed_allocator_declines():
    code = ('static void *calloc(unsigned long n, unsigned long w){ return 0; }'
            'int f(int s){ int *p = calloc(2, sizeof(int)); if (p == 0) return 0;'
            ' int v = p[0]; free(p); return v; }')
    with pytest.raises(state.Unsupported):
        prove(code)


def test_record_heap_element_count_comes_from_the_sizeof_idiom():
    # A record's byte width depends on padding this model does not carry, so the
    # count is taken from the allocation shape instead of dividing a byte total.
    code = ('struct P { int a; int b; };'
            'int f(int s){ struct P *p = malloc(2 * sizeof *p); if (p == 0) return 0;'
            ' p[1].a = 5; int v = p[1].a; free(p); return v; }')
    assert bounds(code) == (0, 5)


def test_calloc_record_members_start_zeroed():
    code = ('struct P { int a; int b; };'
            'int f(int s){ struct P *p = calloc(2, sizeof *p); if (p == 0) return 0;'
            ' int v = p[1].b; free(p); return v; }')
    assert bounds(code) == (0, 0)


def test_malloc_record_member_read_before_write_declines():
    code = ('struct P { int a; int b; };'
            'int f(int s){ struct P *p = malloc(2 * sizeof *p); if (p == 0) return 0;'
            ' int v = p[1].b; free(p); return v; }')
    with pytest.raises(state.Unsupported):
        prove(code)


def test_record_allocation_not_tied_to_its_element_declines():
    # A raw byte count would need the padded width, so it declines rather than
    # guessing a layout.
    code = ('struct P { int a; int b; };'
            'int f(int s){ struct P *p = malloc(16); if (p == 0) return 0;'
            ' p[0].a = 1; int v = p[0].a; free(p); return v; }')
    with pytest.raises(state.Unsupported):
        prove(code)


def test_record_allocation_sized_by_a_different_type_declines():
    code = ('struct P { int a; int b; }; struct Q { int c; };'
            'int f(int s){ struct P *p = malloc(2 * sizeof(struct Q)); if (p == 0) return 0;'
            ' p[0].a = 1; int v = p[0].a; free(p); return v; }')
    with pytest.raises(state.Unsupported):
        prove(code)


def test_record_index_past_the_extent_declines():
    code = ('struct P { int a; int b; };'
            'int f(int s){ struct P *p = calloc(2, sizeof *p); if (p == 0) return 0;'
            ' int v = p[2].a; free(p); return v; }')
    with pytest.raises(state.Unsupported):
        prove(code)


def test_record_nonconstant_count_declines():
    code = ('struct P { int a; int b; };'
            'int f(int s){ int n = s & 3; struct P *p = calloc(n, sizeof *p);'
            ' if (p == 0) return 0; p[0].a = 1; int v = p[0].a; free(p); return v; }')
    with pytest.raises(state.Unsupported):
        prove(code)
