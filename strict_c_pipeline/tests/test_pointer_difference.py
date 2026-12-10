"""Twins for pointer difference (ptrdiff_t): p - q between two pointer
values into the same object, including a bare array name decaying to a
pointer. Plain integer subtraction is unaffected.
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


def test_pointer_minus_bare_array_name():
    code = ('int f(int s){ int a[8]; long d=0;'
            ' for (int *p=a; p<a+8; ++p) { d = p - a; }'
            ' return (int)d; }')
    assert bounds(code) == (7, 7)


def test_pointer_minus_pointer_same_object():
    code = 'int f(int s){ int a[8]; int *p=a+3; int *q=a+1; long d=p-q; return (int)d; }'
    assert bounds(code) == (2, 2)


def test_pointer_self_difference_is_zero():
    code = 'int f(int s){ int a[4]; int *p=a+2; long d=p-p; return (int)d; }'
    assert bounds(code) == (0, 0)


def test_pointer_difference_between_different_objects_declines():
    code = ('int f(int s){ int a[4]={0,0,0,0}; int b[4]={0,0,0,0};'
            ' int *p=a; int *q=b; long d=p-q; return (int)d; }')
    with pytest.raises(state.Unsupported):
        prove(code)


def test_plain_integer_subtraction_is_unaffected():
    code = 'int f(int s){ int a=9; int b=4; return a-b; }'
    assert bounds(code) == (5, 5)


def test_pointer_minus_integer_offset_still_uses_the_existing_path():
    # A single pointer minus a plain integer offset (not two pointers) must
    # not be captured by the new ptrdiff branch; it keeps using whatever
    # path already handled it (here, the Decl-initializer pointer-offset
    # resolution), so this stays exactly as sound as before this change.
    code = 'int f(int s){ int a[4]={5,6,7,8}; int *p=a+3; int *q=p-2; return *q; }'
    assert bounds(code) == (6, 6)
