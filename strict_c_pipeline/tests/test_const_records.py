"""Twins for const-qualified record types.

A const record is an ordinary record the holder may not write, exactly as a const
scalar is. Writability is tracked separately, so the qualifier alone is not a
reason to decline the type.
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
    v = prove(code, name)
    return (v.low, v.high)


def test_const_record_local_is_read():
    code = ('struct P { int a; int b; };'
            'int f(int s){ struct P p; p.a = 4; p.b = 1; const struct P q = p; return q.a; }')
    assert bounds(code) == (4, 4)


def test_const_record_member_write_declines():
    code = ('struct P { int a; int b; };'
            'int f(int s){ struct P p; p.a = 4; p.b = 1; const struct P q = p; q.a = 9; return q.a; }')
    with pytest.raises(state.Unsupported):
        prove(code)


def test_inline_record_definition_still_declines():
    # An inline definition inside a declaration has no named layout to reuse.
    code = 'int f(int s){ struct { int a; } p; p.a = 1; return p.a; }'
    with pytest.raises(state.Unsupported):
        prove(code)


def test_volatile_record_still_declines():
    code = ('struct P { int a; };'
            'int f(int s){ struct P p; p.a = 1; volatile struct P q = p; return q.a; }')
    with pytest.raises(state.Unsupported):
        prove(code)
