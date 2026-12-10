"""Twins for `~` (bitwise complement) applied to a signed integer kind.

The complement handler only ever accepted UNSIGNED_LIMITS kinds. C11
6.5.3.3p4 defines ~x as the bitwise complement of x's value, equal to
-x-1 exactly for every representable signed int -- unlike unary -, there
is no INT_MIN-style UB case (~INT_MIN == INT_MAX, representable), so the
sound range Bounds(-high-1, -low-1) never overflows the kind's own range.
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


def test_signed_complement_of_constant_matches_c_semantics():
    # ~5 == -6 for a signed int.
    assert bounds('int f(int x){int v=5; return ~v;}') == (-6, -6)


def test_signed_complement_of_zero():
    assert bounds('int f(int x){int v=0; return ~v;}') == (-1, -1)


def test_signed_complement_of_negative_one_is_zero():
    assert bounds('int f(int x){int v=-1; return ~v;}') == (0, 0)


def test_signed_complement_full_domain_stays_in_range():
    # ~x for the full signed-int domain must stay within [INT_MIN, INT_MAX]
    # with no overflow error raised.
    assert bounds('int f(int x){return ~x;}') == (-2147483648, 2147483647)


def test_signed_complement_promoted_char_matches_reference_row():
    # The exact shape from the historical row this arc closes: a char-typed
    # operand promoted to int before complement, then masked back down.
    code = ('int f(int x){unsigned char m=(unsigned char)x; '
            'unsigned char r=(unsigned char)((int)~m); return (int)r;}')
    assert bounds(code) == (0, 255)


def test_unsigned_complement_is_unaffected():
    # The pre-existing unsigned path must keep producing the same result
    # (kept in an unsigned char so the complement's value stays in range
    # for the return type, avoiding an unrelated out-of-range cast).
    code = 'int f(int x){unsigned char v=5u; unsigned char r=~v; return (int)r;}'
    assert bounds(code) == (250, 250)
