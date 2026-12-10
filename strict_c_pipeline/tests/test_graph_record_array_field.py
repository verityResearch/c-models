"""Twins for a fixed-size array member inside a GraphProof record (a struct
with at least one pointer field, so it is proved by GraphProof rather than
the base StateProof).

GraphProof.new_record() called scalar_type() unconditionally per field, the
same gap the base engine had -- a struct with an array member AND a pointer
member (any pointer field routes the whole translation unit to GraphProof)
declined outright at construction. Added the matching ArrayDecl-recognition
branch there too.

Read and write through such a field now work too. GraphProof stores a
plain stack-local record as a `Ref` into a stack-tagged heap slot rather
than the bare `Record` binding the base engine's array_access/assign
extension assumes, so `s.arr[i]` is resolved through graph_record() in this
engine's own expr/assign instead of falling through to the base engine,
which refused it as `nonlocal or aliased array`. The extent, the
uninitialized-cell refusal and the char portability refusal all match what
the base engine does at the equivalent site.
"""
import pytest

from src.verification import forced_edge_state as state
pytestmark = pytest.mark.usefixtures("state_proof_enabled")


def prove(code, name='f'):
    functions = state.parsed_functions(code)
    proof = state.make_proof(functions)
    with state._RecursionLimit():
        return proof.call(name, state.full_domain_arguments(proof, name))


def test_graph_record_with_array_and_pointer_field_constructs_without_crashing():
    # Never accesses the array field -- exercises construction only.
    code = ('struct Node { int vals[3]; struct Node *next; }; '
            'int f(int x){struct Node n; n.next=0; return 1;}')
    value = prove(code)
    assert (value.low, value.high) == (1, 1)


def test_graph_record_array_field_write_then_read_proves():
    # The store lands in the member and reads back, through a Ref into a
    # stack-tagged heap slot. Previously this declined because the access
    # fell through to the base engine, which cannot resolve a member held
    # that way.
    code = ('struct Node { int vals[3]; struct Node *next; }; '
            'int f(int x){struct Node n; n.vals[0]=1; n.next=0; return n.vals[0];}')
    value = prove(code)
    assert (value.low, value.high) == (1, 1)


def test_graph_record_array_field_uninitialized_read_declines():
    # The cell was never written, so there is no value to read.
    code = ('struct Node { int vals[3]; struct Node *next; }; '
            'int f(int x){struct Node n; n.next=0; return n.vals[0];}')
    with pytest.raises(state.Unsupported) as raised:
        prove(code)
    assert 'uninitialized graph member' in str(raised.value)


def test_graph_record_array_field_out_of_bounds_declines():
    code = ('struct Node { int vals[3]; struct Node *next; }; '
            'int f(int x){struct Node n; n.next=0; n.vals[5]=1; return 0;}')
    with pytest.raises(state.Unsupported) as raised:
        prove(code)
    assert 'array index not proven in bounds' in str(raised.value)
