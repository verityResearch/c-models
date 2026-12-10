"""Twins for `x = helper(arr, ...)` and `p[i] = helper(arr, ...)` where
helper takes a pointer parameter (an array-effect helper), and for the
same return/assignment forms inside a graph-engine root.

Only the declaration form `T r = helper(arr, ...);` (and the discarded
statement form, and since 5443a44be the return form) reached the effect
interpreter; an assignment went through the generic expression path,
read the array argument as a scalar and declined with 'uninitialized or
non-scalar read'. C11 6.5.16 sequences the helper (a full expression)
before the store, so the statement is exactly `T tmp = helper(arr, ...);
x = tmp;`. Both the return and the assignment forms now share one
desugar, effect_result_statement, which dispatches the declaration
through statement() -- so in a graph root the declaration reaches the
graph engine's own call dispatch (the disjoint-array delegate for a
numeric-array helper, invoke() for a graph helper) and the follow-up
return or store stays graph-shaped.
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
static int sum3(const int *d, int n) {
    int acc = 0;
    for (int i = 0; i < n; ++i) acc += d[i];
    return acc;
}
'''


def test_assignment_to_a_scalar_proves_like_the_declaration_form():
    assigned = SUM + '''
int f(int x) {
    int a[3];
    a[0] = x % 5; a[1] = 1; a[2] = 2;
    int t = 0;
    t = sum3(a, 3);
    return t;
}
'''
    declared = SUM + '''
int f(int x) {
    int a[3];
    a[0] = x % 5; a[1] = 1; a[2] = 2;
    int t = sum3(a, 3);
    return t;
}
'''
    assert bounds(assigned) == bounds(declared) == (-1, 7)


def test_assignment_to_an_array_cell_proves():
    code = SUM + '''
int f(int x) {
    int a[3];
    a[0] = x % 5; a[1] = 1; a[2] = 2;
    int p[2];
    for (int r = 0; r < 2; ++r) { p[r] = sum3(a, 3); }
    return p[0] + p[1];
}
'''
    assert bounds(code) == (-2, 14)


def test_assignment_still_writes_the_borrowed_array_back():
    code = '''
static int bump(int *d, int n) {
    int t = 0;
    for (int i = 0; i < n; ++i) { d[i] += 1; t += d[i]; }
    return t;
}
int f(int x) {
    int a[2];
    a[0] = x % 3; a[1] = 1;
    int t = 0;
    t = bump(a, 2);
    return t * 100 + a[0] + a[1];
}
'''
    # a[0] in [-2,2] -> [-1,3], a[1] -> 2, t = a[0] + a[1] in [1,5].
    assert bounds(code) == (101, 505)


def test_assignment_inside_an_effect_helper_proves_per_exit():
    code = '''
static int sum2(const int *d) { return d[0] + d[1]; }
static int outer(int *d, int flag) {
    int t = 0;
    d[0] = 5;
    t = sum2(d);
    if (flag) d[1] = t;
    return t;
}
int f(int x) {
    int a[2];
    a[0] = 0; a[1] = 1;
    int t = outer(a, x % 2);
    return t * 100 + a[0] + a[1];
}
'''
    # t = 6; flag: a = {5, 6} -> 611, else a = {5, 1} -> 606.
    assert bounds(code) == (606, 611)


def test_assignment_with_a_shadowing_temporary_name_still_proves():
    code = SUM + '''
int f(int x) {
    int a[3];
    a[0] = x % 5; a[1] = 1; a[2] = 2;
    int _effect_result = 4;
    int t = 0;
    t = sum3(a, 3);
    return t + _effect_result;
}
'''
    assert bounds(code) == (3, 11)


def test_assignment_from_a_void_helper_declines():
    code = '''
static void fill(int *d, int n) { for (int i = 0; i < n; ++i) d[i] = i; }
int f(int x) {
    int a[3];
    int t = 0;
    t = fill(a, 3);
    return t;
}
'''
    with pytest.raises(state.Unsupported, match='value assigned from void helper'):
        prove(code)


def test_compound_assignment_from_an_effect_call_is_unchanged():
    # Only the plain `=` store is the declaration form; `t += helper(arr)`
    # still declines exactly as before.
    code = SUM + '''
int f(int x) {
    int a[3];
    a[0] = x % 5; a[1] = 1; a[2] = 2;
    int t = 1;
    t += sum3(a, 3);
    return t;
}
'''
    with pytest.raises(state.Unsupported, match='uninitialized or non-scalar read'):
        prove(code)


GRAPH = '''
struct N { int v; struct N *next; };
static int sum3(const int *d, int n) {
    int acc = 0;
    for (int i = 0; i < n; ++i) acc += d[i];
    return acc;
}
static int len(const struct N *h) {
    int c = 0;
    for (const struct N *p = h; p != 0; p = p->next) ++c;
    return c;
}
'''


def test_graph_root_returns_an_array_helper_result():
    # A root with a pointer-field struct is a graph-engine root; the
    # numeric-array helper in return position reaches the graph engine's
    # disjoint-array delegate through the same desugar.
    code = GRAPH + '''
int f(int x) {
    int a[3];
    a[0] = x % 5; a[1] = 1; a[2] = 2;
    struct N n1; n1.v = 1; n1.next = 0;
    return sum3(a, 3);
}
'''
    assert bounds(code) == (-1, 7)


def test_graph_root_stores_an_array_helper_result_in_a_cell():
    code = GRAPH + '''
int f(int x) {
    int a[3];
    a[0] = x % 5; a[1] = 1; a[2] = 2;
    int p[2];
    p[0] = 0;
    p[1] = sum3(a, 3);
    struct N n1; n1.v = 1; n1.next = 0;
    return p[1];
}
'''
    assert bounds(code) == (-1, 7)


def test_graph_helper_in_return_and_assignment_position_is_unchanged():
    # A graph helper (struct-pointer parameter) keeps proving through the
    # graph engine's own call machinery in every position.
    returned = GRAPH + '''
int f(int x) {
    struct N *h = malloc(sizeof *h);
    if (h == 0) return -1;
    h->v = x % 3; h->next = 0;
    int c = len(h);
    free(h);
    return c;
}
'''
    assert bounds(returned) == (-1, 1)
    direct = GRAPH + '''
int f(int x) {
    struct N n1; n1.v = x % 3; n1.next = 0;
    return len(&n1);
}
'''
    assert bounds(direct) == (1, 1)
    stored = GRAPH + '''
int f(int x) {
    struct N n1; n1.v = x % 3; n1.next = 0;
    int p[2];
    p[0] = 0;
    p[1] = len(&n1);
    return p[1];
}
'''
    assert bounds(stored) == (1, 1)


TREE = '''
struct T { int k; struct T *left; struct T *right; };
static struct T *mk(int k) {
    struct T *n = malloc(sizeof *n);
    if (n == 0) return 0;
    n->k = k; n->left = 0; n->right = 0;
    return n;
}
static void fr(struct T *n) { if (n == 0) return; fr(n->left); fr(n->right); free(n); }
'''


def test_graph_root_stores_an_allocating_call_into_a_field():
    # `r->left = mk(1)`: the allocating graph call in store position used
    # to decline as an 'effectful nested graph expression'; only the
    # named-local form `struct T *l = mk(1); r->left = l;` proved.
    stored = TREE + '''
int f(int x) {
    struct T *r = mk(x % 7);
    if (r == 0) return -1;
    r->left = mk(1);
    int c = (r->left != 0) ? 1 : 0;
    fr(r);
    return c;
}
'''
    named = stored.replace('    r->left = mk(1);', '    struct T *l = mk(1);\n    r->left = l;')
    assert bounds(stored) == bounds(named) == (-1, 1)


def test_graph_root_returns_an_allocating_call_through_recursion():
    # `return mk(k)` inside a recursive insert, and the insert's own
    # `r->left = ins(r->left, k)` field store of a recursive call.
    code = TREE + '''
static struct T *ins(struct T *r, int k) {
    if (r == 0) return mk(k);
    if (k < r->k) r->left = ins(r->left, k); else r->right = ins(r->right, k);
    return r;
}
int f(int x) {
    struct T *r = 0;
    r = ins(r, x % 7);
    r = ins(r, 3);
    int c = (r != 0) ? 1 : 0;
    fr(r);
    return c;
}
'''
    assert bounds(code) == (0, 1)
