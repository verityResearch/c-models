"""Twins for `return helper(arr, ...)` where helper is an array-effect
helper (one taking a pointer parameter).

Only the declaration form `T r = helper(arr, ...);` (and the discarded
statement form) used to reach array_effect_declaration; a call in return
position went through the generic expr() path, which reads the array
argument as a scalar and declines with 'uninitialized or non-scalar read'.
C11 6.8.6.4 makes `return helper(arr)` exactly `T tmp = helper(arr);
return tmp;` (the operand is converted to the return type either way), so
the Return statement now runs that same declaration form and returns the
bound result from every exit. Everything else about the call (write-back
of the borrowed arrays, per-exit states, heap-leak and void checks) is the
existing machinery, exercised below rather than assumed.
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


def test_return_of_effect_call_proves_like_the_declaration_form():
    direct = SUM + '''
int f(int x) {
    int a[3];
    a[0] = x % 5; a[1] = 1; a[2] = 2;
    return sum3(a, 3);
}
'''
    declared = SUM + '''
int f(int x) {
    int a[3];
    a[0] = x % 5; a[1] = 1; a[2] = 2;
    int r = sum3(a, 3);
    return r;
}
'''
    assert bounds(direct) == bounds(declared) == (-1, 7)


def test_return_converts_the_helper_result_to_the_return_type():
    # A long helper returned from a long function keeps the long result.
    code = '''
static long sum3(const int *d, int n) {
    long acc = 0;
    for (int i = 0; i < n; ++i) acc += d[i];
    return acc;
}
long f(int x) {
    int a[3];
    a[0] = x % 5; a[1] = 1; a[2] = 2;
    return sum3(a, 3);
}
'''
    assert bounds(code) == (-1, 7)


def test_return_inside_an_effect_helper_still_writes_back_on_every_exit():
    # The helper that returns through a nested effect call has two exits;
    # each writes its borrowed array back to the caller, which reads it.
    code = '''
static int sum2(const int *d) { return d[0] + d[1]; }
static int outer(int *d, int flag) {
    d[0] = 5;
    if (flag) return sum2(d);
    d[1] = 7;
    return sum2(d);
}
int f(int x) {
    int a[2];
    a[0] = 0; a[1] = 1;
    int t = outer(a, x % 2);
    return t * 100 + a[0] + a[1];
}
'''
    # flag: t = 5 + 1 = 6, a = {5, 1} -> 606; else t = 12, a = {5, 7} -> 1212.
    assert bounds(code) == (606, 1212)


def test_return_effect_call_with_a_shadowing_local_name_still_proves():
    code = SUM + '''
int f(int x) {
    int a[3];
    a[0] = x % 5; a[1] = 1; a[2] = 2;
    int _effect_result = 4;
    return sum3(a, 3);
}
'''
    assert bounds(code) == (-1, 7)


def test_return_of_a_void_helper_declines():
    code = '''
static void fill(int *d, int n) { for (int i = 0; i < n; ++i) d[i] = i; }
int f(int x) {
    int a[3];
    return fill(a, 3);
}
'''
    with pytest.raises(state.Unsupported, match='value returned from void helper'):
        prove(code)


def test_return_effect_call_still_refuses_to_leak_allocated_storage():
    code = SUM + '''
int f(int x) {
    int *a = malloc(3 * sizeof *a);
    if (a == 0) return -1;
    a[0] = x % 5; a[1] = 1; a[2] = 2;
    return sum3(a, 3);
}
'''
    with pytest.raises(state.Unsupported, match='allocated storage returned without cleanup'):
        prove(code)


def test_effect_call_nested_in_a_return_expression_is_unchanged():
    # Only a bare call in return position is the declaration form; a call
    # nested inside a larger expression still declines exactly as before.
    code = SUM + '''
int f(int x) {
    int a[3];
    a[0] = x % 5; a[1] = 1; a[2] = 2;
    return sum3(a, 3) + 1;
}
'''
    with pytest.raises(state.Unsupported, match='uninitialized or non-scalar read'):
        prove(code)
