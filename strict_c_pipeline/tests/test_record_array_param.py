"""Twins for a borrowed array-of-records parameter (struct Cell *cells).

array_effect_declaration's borrowed-array-parameter gate required a
NUMERIC element kind unconditionally, so a record-typed array parameter
(struct Cell *cells) always declined even when every other condition
already held. Widened to also accept a bound, known record kind.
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


CELL = 'struct Cell {int a;int b;};'


def test_borrowed_record_array_parameter_write_proves():
    code = (CELL + 'static void fill(struct Cell *c){c[0].a=5;c[0].b=6;}'
            'int f(int x){struct Cell c[1];fill(c);return c[0].a+c[0].b;}')
    assert bounds(code) == (11, 11)


def test_borrowed_record_array_element_kind_mismatch_declines():
    code = (CELL + 'struct Other{int z;};'
            'static void fill(struct Other *c){c[0].z=5;}'
            'int f(int x){struct Cell c[1];fill((struct Other*)c);return c[0].a;}')
    with pytest.raises(state.Unsupported):
        prove(code)


def test_plain_numeric_array_parameter_is_unaffected():
    code = 'static void fill(int *a){a[0]=11;}int f(int x){int a[1];fill(a);return a[0];}'
    assert bounds(code) == (11, 11)
