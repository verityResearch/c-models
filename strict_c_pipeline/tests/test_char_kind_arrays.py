"""Twins for unsigned char / signed char local arrays.

declare_array and the generic ArrayRef assign both special-cased only the
plain 'char' kind (storing/promoting cells as 'int' internally, matching
integer promotion, and enforcing char's own portable range on write).
Widened both to the same treatment for every CHAR_KINDS entry, using each
kind's own CHAR_LIMITS range rather than char's specifically.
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


def test_unsigned_char_array_read_and_write_proves():
    code = 'int f(int x){unsigned char a[3];a[0]=10;a[1]=250;a[2]=5;int s=a[0]+a[1]+a[2];return s;}'
    assert bounds(code) == (265, 265)


def test_unsigned_char_array_full_domain_write_stays_bounded():
    code = 'int f(int x){unsigned char a[1];a[0]=(unsigned char)x;return a[0];}'
    assert bounds(code) == (0, 255)


def test_signed_char_array_read_and_write_proves():
    code = 'int f(int x){signed char a[2];a[0]=-5;a[1]=100;return a[0]+a[1];}'
    assert bounds(code) == (95, 95)


def test_unsigned_char_array_literal_out_of_range_declines():
    code = 'int f(int x){unsigned char a[1];a[0]=300;return a[0];}'
    with pytest.raises(state.Unsupported):
        prove(code)


def test_plain_char_array_is_unaffected():
    code = 'int f(int x){char a[3];a[0]=65;a[1]=66;int s=a[0]+a[1];return s;}'
    assert bounds(code) == (131, 131)


def test_plain_int_array_is_unaffected():
    code = 'int f(int x){int a[3]={1,2,3};return a[1];}'
    assert bounds(code) == (2, 2)
