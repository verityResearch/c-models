"""Refutation twins for complete declared root domains (plan 1.3a).

A root is proved over the whole range its declared parameter types admit. These
tests pin which types have such a range and which never do, and that widening the
set of admissible roots does not widen any proof.
"""
import pytest

from src.verification import forced_edge_state as state
pytestmark = pytest.mark.usefixtures("state_proof_enabled")


def prove(code, name):
    functions = state.parsed_functions(code)
    proof = state.make_proof(functions)
    with state._RecursionLimit():
        return proof.call(name, state.full_domain_arguments(proof, name))


def test_unsigned_root_is_proved_over_its_whole_declared_range():
    code = 'unsigned f(unsigned v) { return v >> 24; }'
    value = prove(code, 'f')
    assert value.kind == 'unsigned int'
    assert (value.low, value.high) == (0, 255)


def test_size_t_root_carries_the_full_unsigned_long_range():
    code = 'size_t f(size_t n) { return n >> 60; }'
    value = prove(code, 'f')
    assert (value.low, value.high) == (0, 15)


def test_declared_domain_names_only_complete_ranges():
    assert state.declared_domain('int') == (-(1 << 31), (1 << 31) - 1)
    assert state.declared_domain('unsigned int') == (0, (1 << 32) - 1)
    assert state.declared_domain('size_t') == (0, (1 << 64) - 1)
    # A pointer has no declared range; its extent comes from outside.
    assert state.declared_domain('ptr:record:foo') is None
    assert state.declared_domain('void') is None


def test_pointer_root_is_still_declined():
    # An external pointer's extent and validity are not a declared domain, so a
    # root taking one must decline rather than assume any accessible length.
    code = 'int f(const int *p) { return p[0]; }'
    with pytest.raises(state.Unsupported):
        prove(code, 'f')


def test_widening_the_root_set_does_not_widen_an_overflow_proof():
    # An unsigned root is admissible, but genuine signed overflow inside it must
    # still decline instead of being proved on the wider entry domain.
    code = 'int f(unsigned v) { int x = (int)(v & 0x7fffffffu); return x + 2147483647; }'
    with pytest.raises(state.Unsupported):
        prove(code, 'f')


def test_unsigned_wraparound_is_modelled_not_treated_as_overflow():
    # Unsigned arithmetic wraps by definition; the proof must carry the wrapped
    # range rather than declining as if it were signed overflow.
    code = 'unsigned f(unsigned v) { return v + 1u; }'
    value = prove(code, 'f')
    assert (value.low, value.high) == (0, (1 << 32) - 1)
