"""Twins for scalar out-parameters of any numeric kind (Phase B.1)."""
import pytest
from src.verification import forced_edge_state as state
pytestmark = pytest.mark.usefixtures("state_proof_enabled")


def prove(code, name='f'):
    fns = state.parsed_functions(code); proof = state.make_proof(fns)
    with state._RecursionLimit():
        return proof.call(name, state.full_domain_arguments(proof, name))


def bounds(code, name='f'):
    v = prove(code, name); return (v.low, v.high)


def declines(code, name='f'):
    with pytest.raises(state.Unsupported):
        prove(code, name)


def test_size_t_counter_incremented_through_the_pointer():
    code = ('static int bump(size_t *len){ ++(*len); return 1; }'
            ' int f(int s){ size_t len = 3; int k = bump(&len); return (int)len; }')
    assert bounds(code) == (4, 4)


def test_long_out_parameter_assigned_through_the_pointer():
    code = ('static int setv(long *o){ *o = 42; return 0; }'
            ' int f(int s){ long v = 0; int k = setv(&v); return (int)v; }')
    assert bounds(code) == (42, 42)


def test_unsigned_out_parameter_wraps_by_its_own_kind():
    code = ('static int dec(unsigned *u){ *u = *u - 1u; return 0; }'
            ' int f(int s){ unsigned u = 0u; int k = dec(&u); return (int)(u >> 31); }')
    assert bounds(code) == (1, 1)


def test_int_out_parameter_still_works():
    code = ('static int setv(int *o){ *o = 7; return 0; }'
            ' int f(int s){ int v = 0; int k = setv(&v); return v; }')
    assert bounds(code) == (7, 7)


def test_kind_mismatch_between_argument_and_parameter_declines():
    # A size_t counter must not be narrowed through an int-typed pointer.
    declines('static int bump(int *len){ ++(*len); return 1; }'
             ' int f(int s){ size_t len = 3; int k = bump(&len); return (int)len; }')


def test_const_out_parameter_refuses_a_write():
    declines('static int bad(const size_t *len){ *len = 1; return 0; }'
             ' int f(int s){ size_t len = 3; int k = bad(&len); return (int)len; }')


def test_uninitialized_out_parameter_read_before_write_declines():
    declines('static int rd(size_t *o){ return (int)*o; }'
             ' int f(int s){ size_t v; int k = rd(&v); return k; }')


def test_out_parameter_write_survives_the_call_on_every_path():
    code = ('static int setv(size_t *o, int c){ if (c) *o = 5; else *o = 9; return 0; }'
            ' int f(int s){ size_t v = 0; int k = setv(&v, s > 0); return (int)v; }')
    assert bounds(code) == (5, 9)
