"""Twins for deferred pointer storage: `T *p = NULL;` (or `T *p;`) followed
by `p = malloc(...)`, and the `p = NULL` rebinding that usually follows the
free.

A pointer was modelled only when its DECLARATION was the allocator call, so
`long *p = malloc(...)` proved while `long *p = 0; p = malloc(...)` declined
at the declaration, with or without a storage class. The declaration now
binds a pointer that owns nothing and the later assignment routes to the
same heap_declaration machinery.

The soundness argument is ownership. The leak obligation is discharged at
return by scanning the frame for a heap-owning binding, and it is keyed on
the NAME, so rebinding a pointer that still owns a block would retire the
obligation with it and turn a leak into a proof. An assignment over live
storage therefore declines rather than rebinding.

Storage classes are admitted only on this declaration and with a weaker
binding. An automatic `T *p = NULL` is null on entry to every call; a static
one is null only on the first call and retains what the previous call left,
and this model proves one call. So a static is bound as holding no block but
with an unknown value, which keeps a read before assignment declining while
leaving assignment-before-read -- the shape both target rows have --
unaffected.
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


def test_deferred_allocation_proves_like_the_declaration_form():
    deferred = '''
int f(int x) {
    long *p = 0;
    p = malloc(4 * sizeof *p);
    if (p == 0) return -1;
    p[0] = x % 5;
    int r = (int)p[0];
    free(p);
    return r;
}
'''
    declared = '''
int f(int x) {
    long *p = malloc(4 * sizeof *p);
    if (p == 0) return -1;
    p[0] = x % 5;
    int r = (int)p[0];
    free(p);
    return r;
}
'''
    assert bounds(deferred) == bounds(declared) == (-4, 4)


def test_uninitialised_pointer_declaration_is_the_same_shape():
    code = '''
int f(int x) {
    long *p;
    p = malloc(4 * sizeof *p);
    if (p == 0) return -1;
    p[0] = x % 5;
    int r = (int)p[0];
    free(p);
    return r;
}
'''
    assert bounds(code) == (-4, 4)


def test_null_rebinding_after_a_free_proves():
    code = '''
int f(int x) {
    long *p = 0;
    p = malloc(4 * sizeof *p);
    if (p == 0) return -1;
    p[0] = x % 5;
    int r = (int)p[0];
    free(p);
    p = 0;
    return r;
}
'''
    assert bounds(code) == (-4, 4)


def test_allocation_over_live_storage_declines():
    # Rebinding a pointer that still owns a block would retire the leak
    # obligation with the old binding.
    code = '''
int f(int x) {
    long *p = 0;
    p = malloc(4 * sizeof *p);
    if (p == 0) return -1;
    p = malloc(4 * sizeof *p);
    if (p == 0) return -1;
    free(p);
    return 0;
}
'''
    with pytest.raises(state.Unsupported, match='allocation over live storage'):
        prove(code)


def test_null_assignment_over_live_storage_declines():
    code = '''
int f(int x) {
    long *p = 0;
    p = malloc(4 * sizeof *p);
    if (p == 0) return -1;
    p = 0;
    return 0;
}
'''
    with pytest.raises(state.Unsupported, match='allocation over live storage'):
        prove(code)


def test_deferred_allocation_still_refuses_to_leak_at_return():
    code = '''
int f(int x) {
    long *p = 0;
    p = malloc(4 * sizeof *p);
    if (p == 0) return -1;
    p[0] = x % 5;
    return (int)p[0];
}
'''
    with pytest.raises(state.Unsupported, match='allocated storage returned without cleanup'):
        prove(code)


def test_deferred_allocation_still_refuses_use_after_free_and_double_free():
    after_free = '''
int f(int x) {
    long *p = 0;
    p = malloc(4 * sizeof *p);
    if (p == 0) return -1;
    free(p);
    p[0] = 1;
    return 0;
}
'''
    twice = '''
int f(int x) {
    long *p = 0;
    p = malloc(4 * sizeof *p);
    if (p == 0) return -1;
    free(p);
    free(p);
    return 0;
}
'''
    with pytest.raises(state.Unsupported):
        prove(after_free)
    with pytest.raises(state.Unsupported):
        prove(twice)


def test_static_pointer_read_before_assignment_declines():
    # A static retains what the previous call left, and this model proves one
    # call, so its incoming value is unknown rather than null.
    code = '''
int f(int x) {
    static long *p = 0;
    if (p == 0) return 7;
    return (int)p[0];
}
'''
    with pytest.raises(state.Unsupported):
        prove(code)


def test_automatic_pointer_read_before_assignment_is_null():
    # The same read on an automatic pointer is null on entry to every call.
    code = '''
int f(int x) {
    long *p = 0;
    if (p == 0) return 7;
    return (int)p[0];
}
'''
    assert bounds(code) == (7, 7)


def test_static_pointer_assigned_before_any_read_proves():
    code = '''
int f(int x) {
    static long *p = 0;
    p = malloc(4 * sizeof *p);
    if (p == 0) return -1;
    p[0] = x % 5;
    int r = (int)p[0];
    free(p);
    return r;
}
'''
    assert bounds(code) == (-4, 4)


def test_thread_local_makes_no_difference():
    plain = '''
int f(int x) {
    static long *p = 0;
    p = malloc(4 * sizeof *p);
    if (p == 0) return -1;
    p[0] = x % 5;
    int r = (int)p[0];
    free(p);
    return r;
}
'''
    threaded = plain.replace('static long *p', 'static _Thread_local long *p')
    assert bounds(plain) == bounds(threaded) == (-4, 4)


def test_unsupported_pointer_storage_class_declines():
    code = '''
int f(int x) {
    extern long *p;
    p = malloc(4 * sizeof *p);
    if (p == 0) return -1;
    free(p);
    return 0;
}
'''
    with pytest.raises(state.Unsupported):
        prove(code)
