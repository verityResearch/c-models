"""Twins for a helper function returning a struct by value.

call()'s return-kind gate only ever accepted NUMERIC_KINDS, even though
a record return is already handled end to end elsewhere: new_record()
already restricts every field of a record kind to NUMERIC_KINDS before
it can exist, join()/self.joined() already merge Record results across
paths, and any record with a pointer field is routed to GraphProof
before StateProof.call is ever reached (make_proof) -- so a record kind
reaching this gate is always pointer-field-free. Only the gate itself
never admitted it. statement()'s Return handling separately needed a
Record-aware branch: it unconditionally re-narrowed every returned value
through self.value(kind, value.low, value.high), which assumes a scalar
Bounds and crashes on a Record.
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


def test_struct_by_value_return_proves_both_fields():
    code = ('struct Pair {int a; int b;}; '
            'static struct Pair make(int x){struct Pair p; p.a=x+1; p.b=x*2; return p;} '
            'int f(int x){struct Pair p=make(3); return p.a+p.b;}')
    assert bounds(code) == (10, 10)


def test_struct_by_value_return_full_domain_stays_bounded():
    code = ('struct Pair {int a; int b;}; '
            'static struct Pair make(int x){struct Pair p; p.a=x; p.b=0; return p;} '
            'int f(int x){struct Pair p=make(x); return p.a;}')
    assert bounds(code) == (-2147483648, 2147483647)


def test_struct_by_value_return_used_across_branches_joins_correctly():
    code = ('struct Pair {int a; int b;}; '
            'static struct Pair make(int x){struct Pair p; '
            'if(x>0){p.a=1;p.b=2;} else {p.a=3;p.b=4;} return p;} '
            'int f(int x){struct Pair p=make(x); return p.a+p.b;}')
    assert bounds(code) == (3, 7)


def test_struct_with_pointer_field_is_unaffected_routes_to_graph_engine():
    # A record with a pointer field is already routed to GraphProof before
    # StateProof.call is ever reached -- must stay unaffected by this gate.
    code = ('struct Node {int v; struct Node *next;}; '
            'int f(int x){struct Node n; n.v=x; n.next=0; return n.v;}')
    assert bounds(code) == (-2147483648, 2147483647)


def test_scalar_return_is_unaffected():
    code = 'static int inc(int x){return x+1;} int f(int x){return inc(5);}'
    assert bounds(code) == (6, 6)
