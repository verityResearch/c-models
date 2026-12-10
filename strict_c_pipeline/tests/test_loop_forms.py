"""Refutation twins for the widened loop forms (plan 1.2).

Three header shapes become admissible: an absent initializer, a constant stride
step, and the always-true header of `for (;;)`. Each test pins the boundary of
one of them, so a shape that cannot be shown to terminate still declines instead
of being unrolled into a proof.
"""
import pytest

from src.verification import forced_edge_state as state
pytestmark = pytest.mark.usefixtures("state_proof_enabled")


def prove(code, name):
    functions = state.parsed_functions(code)
    proof = state.make_proof(functions)
    with state._RecursionLimit():
        return proof.call(name, state.full_domain_arguments(proof, name))


def test_absent_initializer_carries_the_variable_in_from_scope():
    code = ('int f(int seed) { int total = 0; int i = 0;'
            ' for (; i < 4; ++i) total += 1; return total; }')
    value = prove(code, 'f')
    assert (value.low, value.high) == (4, 4)


def test_constant_stride_is_admissible():
    code = ('int f(int seed) { int total = 0;'
            ' for (int i = 0; i < 9; i += 3) total += 1; return total; }')
    value = prove(code, 'f')
    assert (value.low, value.high) == (3, 3)


def test_stride_that_overshoots_still_terminates_with_the_right_count():
    code = ('int f(int seed) { int total = 0;'
            ' for (int i = 0; i + 2 < 8; i += 3) total += 1; return total; }')
    value = prove(code, 'f')
    assert (value.low, value.high) == (2, 2)


def test_forever_loop_exits_only_through_break():
    code = ('int f(int seed) { int i = 0;'
            ' for (;;) { if (i >= 5) break; ++i; } return i; }')
    value = prove(code, 'f')
    assert (value.low, value.high) == (5, 5)


def test_forever_loop_without_a_proven_exit_declines():
    # No break and no return: the iteration cap must refuse this rather than
    # letting the unrolling end quietly at the budget.
    code = 'int f(int seed) { int i = 0; for (;;) { ++i; } return i; }'
    with pytest.raises(state.Unsupported):
        prove(code, 'f')


def test_zero_stride_declines():
    # A zero stride never advances the induction variable, so the loop does not
    # terminate and must not be proved.
    code = ('int f(int seed) { int total = 0;'
            ' for (int i = 0; i < 4; i += 0) total += 1; return total; }')
    with pytest.raises(state.Unsupported):
        prove(code, 'f')


def test_unproven_stride_declines():
    # A stride that is not a single value could step differently on different
    # paths, so monotonicity is not established.
    code = ('int f(int seed) { int total = 0; int k = seed & 1;'
            ' for (int i = 0; i < 8; i += k) total += 1; return total; }')
    with pytest.raises(state.Unsupported):
        prove(code, 'f')


def test_negative_stride_declines():
    # `i += -1` against an upper-bound condition runs away from the bound.
    code = ('int f(int seed) { int total = 0;'
            ' for (int i = 0; i < 4; i += -1) total += 1; return total; }')
    with pytest.raises(state.Unsupported):
        prove(code, 'f')


def test_stepped_loop_without_a_condition_declines():
    # `for (i = 0; ; ++i)` keeps stepping with no header exit; that shape is not
    # modelled, so it declines rather than relying on the body alone.
    code = 'int f(int seed) { int i; for (i = 0; ; ++i) { if (i > 3) break; } return i; }'
    with pytest.raises(state.Unsupported):
        prove(code, 'f')


def test_body_mutation_of_the_induction_variable_still_declines():
    code = ('int f(int seed) { int total = 0;'
            ' for (int i = 0; i < 4; i += 2) { i += 1; total += 1; } return total; }')
    with pytest.raises(state.Unsupported):
        prove(code, 'f')
