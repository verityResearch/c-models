"""Twins for a fixed-size array as a struct member (`int a[N];` inside a
struct), read and written through `record.field[index]`.

Three previously-unreachable sites, all purely additive (no existing
passing behavior touched, since a struct with an array member always
declined outright before -- new_record()'s field-type gate called
scalar_type() unconditionally, which has no ArrayDecl case):

- new_record(): an ArrayDecl field is now recognized (numeric/char
  element kind, provably-constant dimension, same convention as a plain
  local array's initial all-None cells).
- array_access()/assign(): a StructRef holder (`s.arr[i]`) is now
  resolved through the record's field instead of only ever accepting a
  plain ID holder.
- join(): array-typed record fields now merge cell-wise across paths
  (blind per-index union, matching every other Array's own join
  convention) instead of crashing when two Record values with an
  Array-valued field needed to join at a branch/loop merge point.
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


def test_record_array_field_write_then_read_proves():
    code = ('struct S {int a[3];}; '
            'int f(int x){struct S s; s.a[0]=1; s.a[1]=2; s.a[2]=3; '
            'return s.a[0]+s.a[1]+s.a[2];}')
    assert bounds(code) == (6, 6)


def test_record_array_field_grown_in_a_loop_proves():
    code = ('struct S {int a[6]; int b[6];}; '
            'int f(int x){struct S s; '
            'for(size_t i=0;i<6;++i){s.a[i]=(int)i; s.b[i]=(int)i*2;} '
            'int sum=0; for(size_t i=0;i<6;++i) sum+=s.a[i]+s.b[i]; return sum;}')
    assert bounds(code) == (45, 45)


def test_record_array_field_char_kind_proves():
    code = ('struct S {unsigned char text[4];}; '
            'int f(int x){struct S s; s.text[0]=10; s.text[1]=250; '
            'return (int)s.text[0]+(int)s.text[1];}')
    assert bounds(code) == (260, 260)


def test_record_array_field_read_before_full_write_still_declines():
    code = ('struct S {int a[3];}; '
            'int f(int x){struct S s; s.a[0]=1; return s.a[1];}')
    with pytest.raises(state.Unsupported):
        prove(code)


def test_record_array_field_out_of_bounds_index_still_declines():
    code = ('struct S {int a[3];}; '
            'int f(int x){struct S s; s.a[0]=1; s.a[1]=2; s.a[2]=3; return s.a[3];}')
    with pytest.raises(state.Unsupported):
        prove(code)


def test_record_array_field_char_out_of_range_write_still_declines():
    code = ('struct S {unsigned char text[2];}; '
            'int f(int x){struct S s; s.text[0]=300; return (int)s.text[0];}')
    with pytest.raises(state.Unsupported):
        prove(code)


def test_plain_scalar_record_field_is_unaffected():
    code = ('struct S {int v;}; '
            'int f(int x){struct S s; s.v=7; return s.v;}')
    assert bounds(code) == (7, 7)


def test_record_with_array_and_pointer_field_proves_on_the_graph_engine():
    # A struct with BOTH an array member and a pointer member routes to
    # GraphProof (any pointer field does), which has its own separate
    # new_record()/array-access machinery. That engine now has the same
    # extension, so this proves rather than declining; the assertion is the
    # VALUE, because a pin that flips from decline to proof means nothing
    # unless the proof is the right one.
    code = ('struct S {char text[8]; struct S *next;}; '
            'int f(int x){struct S s; s.text[0]=65; s.next=0; return (int)s.text[0];}')
    assert bounds(code) == (65, 65)


def test_record_array_char_out_of_range_declines_on_both_engines():
    # The same portability refusal on either side of the engine split: which
    # engine proves a function must never decide whether a store is legal.
    plain = ('struct S {unsigned char text[2];}; '
             'int f(int x){struct S s; s.text[0]=300; return (int)s.text[0];}')
    graph = ('struct S {unsigned char text[2]; struct S *next;}; '
             'int f(int x){struct S s; s.next=0; s.text[0]=300; return (int)s.text[0];}')
    for code in (plain, graph):
        with pytest.raises(state.Unsupported) as raised:
            prove(code)
        assert 'char conversion outside portable range' in str(raised.value)


def test_record_array_char_in_range_still_proves_on_the_graph_engine():
    # The control for the refusal above. Without it, the portability check
    # would pass its own twin just as well by refusing every store, which is
    # the failure mode a negative-only assertion cannot distinguish.
    code = ('struct S {unsigned char text[2]; struct S *next;}; '
            'int f(int x){struct S s; s.next=0; s.text[0]=200; return (int)s.text[0];}')
    assert bounds(code) == (200, 200)


def test_record_array_char_limit_is_per_kind_not_one_fixed_range():
    # 200 fits an unsigned char and does not fit a signed one, so the same
    # store must prove for one kind and decline for the other. A single
    # hardcoded range would treat them alike and pass both twins above.
    unsigned = ('struct S {unsigned char text[2]; struct S *next;}; '
                'int f(int x){struct S s; s.next=0; s.text[0]=200; return (int)s.text[0];}')
    signed = ('struct S {signed char text[2]; struct S *next;}; '
              'int f(int x){struct S s; s.next=0; s.text[0]=200; return (int)s.text[0];}')
    assert bounds(unsigned) == (200, 200)
    with pytest.raises(state.Unsupported) as raised:
        prove(signed)
    assert 'char conversion outside portable range' in str(raised.value)
