"""Twins for `p->field` in the base engine, C11 6.5.2.3p4.

`E1->E2` is defined as `(*E1).E2`. The member read and member store
already resolved a record reached through a cursor once it was spelled
that way -- `(*c).value` proved while `c->value` declined with 'side
effect or unsupported expression', over identical storage. So the arrow
is rewritten to the dereference form and every obligation (the pointer's
bounds, its const-ness, the member's own definedness) is discharged by
the existing dereference and member paths, unchanged.

The graph engine has its own StructRef handling and is not routed
through this rewrite; the last twin pins that it still behaves as before.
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


CELL = 'struct Cell { int value; int width; };\n'


def test_arrow_read_equals_the_dereference_spelling():
    arrow = CELL + '''
int f(int x) {
    struct Cell a[2];
    a[0].value = x % 9; a[1].value = 2;
    const struct Cell *c = a;
    return c->value;
}
'''
    deref = arrow.replace('c->value', '(*c).value')
    subscript = arrow.replace('const struct Cell *c = a;\n    return c->value;', 'return a[0].value;')
    assert bounds(arrow) == bounds(deref) == bounds(subscript) == (-8, 8)


def test_arrow_read_through_a_stepped_cursor():
    code = CELL + '''
int f(int x) {
    struct Cell a[2];
    a[0].value = x % 9; a[1].value = 2;
    const struct Cell *c = a;
    ++c;
    return c->value;
}
'''
    assert bounds(code) == (2, 2)


def test_arrow_read_in_a_cursor_loop():
    code = CELL + '''
int f(int x) {
    struct Cell a[2];
    a[0].value = x % 9; a[1].value = 2;
    const struct Cell *end = a + 2;
    int t = 0;
    for (const struct Cell *c = a; c < end; ++c) t += c->value;
    return t;
}
'''
    assert bounds(code) == (-6, 10)


def test_arrow_store_through_a_writable_cursor_reaches_the_array():
    code = CELL + '''
int f(int x) {
    struct Cell a[2];
    a[0].value = x % 9; a[0].width = 1;
    a[1].value = 2; a[1].width = 1;
    struct Cell *c = a;
    c->value = 7;
    return a[0].value;
}
'''
    assert bounds(code) == (7, 7)


def test_arrow_store_through_a_const_cursor_declines():
    code = CELL + '''
int f(int x) {
    struct Cell a[2];
    a[0].value = x % 9; a[0].width = 1;
    a[1].value = 2; a[1].width = 1;
    const struct Cell *c = a;
    c->value = 7;
    return a[0].value;
}
'''
    with pytest.raises(state.Unsupported):
        prove(code)


def test_arrow_read_past_the_end_declines():
    code = CELL + '''
int f(int x) {
    struct Cell a[2];
    a[0].value = x % 9; a[1].value = 2;
    const struct Cell *c = a + 2;
    return c->value;
}
'''
    with pytest.raises((state.Unsupported, state.Overflow)):
        prove(code)


def test_arrow_read_of_an_unwritten_member_declines():
    code = CELL + '''
int f(int x) {
    struct Cell a[2];
    a[0].value = x % 9;
    a[1].value = 2;
    const struct Cell *c = a;
    return c->width;
}
'''
    with pytest.raises(state.Unsupported):
        prove(code)


def test_arrow_on_a_non_record_declines():
    code = '''
int f(int x) {
    int a[2];
    a[0] = x % 9; a[1] = 2;
    const int *c = a;
    return c->value;
}
'''
    with pytest.raises(state.Unsupported):
        prove(code)


def test_graph_engine_arrow_is_unchanged():
    # A record with a pointer MEMBER routes to the graph engine, which has
    # its own StructRef handling and never sees this rewrite.
    code = '''
struct N { int v; struct N *next; };
int f(int x) {
    struct N n1;
    n1.v = x % 9; n1.next = 0;
    struct N *p = &n1;
    return p->v;
}
'''
    assert bounds(code) == (-8, 8)
