"""Twins for `for (T i = N; i-- > 0;) body` -- postfix decrement embedded
directly in the loop condition, with no separate step clause.

for_loop() only ever recognized a step in the explicit next-clause
(++/--/p++/p-- or +=/-= there); this idiom has no next-clause at all, the
decrement is the value tested by the condition itself. Desugared, narrowly,
to the already-supported step-free comparison form
`while (i > 0) { --i; body; }`, which produces the same value sequence
inside body (N-1 .. 0) and the same true/false exit -- restricted to the
variable being declared fresh in the for-init (so the discarded, C-standard
one's-complement-wrapped exit value is never observable: it is always
popped from every exit state).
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


def test_postfix_decrement_condition_proves_exact_sum():
    code = 'int f(int x){int acc=0; for(size_t i=3;i-->0;){acc+=(int)i;} return acc;}'
    assert bounds(code) == (3, 3)


def test_postfix_decrement_condition_unsigned_accumulator():
    code = 'int f(int x){unsigned acc=0; for(unsigned i=4;i-->0;){acc+=i;} return (int)acc;}'
    assert bounds(code) == (6, 6)


def test_nested_postfix_decrement_loops_prove():
    code = ('int f(int x){int acc=0; for(size_t i=2;i-->0;){for(size_t j=2;j-->0;)'
            '{acc+=(int)(i*10+j);}} return acc;}')
    # i,j each range over 1,0 -> pairs (1,1)(1,0)(0,1)(0,0) -> 11+10+1+0
    assert bounds(code) == (22, 22)


def test_prefix_decrement_in_condition_still_declines():
    # Prefix -- reads the NEW value, a different construct; must not be
    # silently accepted by a postfix-only rewrite.
    code = 'int f(int x){int acc=0; for(size_t i=3;--i>0;){acc+=1;} return acc;}'
    with pytest.raises(state.Unsupported):
        prove(code)


def test_postfix_increment_in_condition_still_declines():
    code = 'int f(int x){int acc=0; for(size_t i=0;i++<3;){acc+=1;} return acc;}'
    with pytest.raises(state.Unsupported):
        prove(code)


def test_postfix_decrement_of_non_id_still_declines():
    code = 'int f(int x){int a[1]={3}; int acc=0; for(;a[0]-->0;){acc+=1;} return acc;}'
    with pytest.raises(state.Unsupported):
        prove(code)


def test_postfix_decrement_condition_with_explicit_step_still_declines():
    # Two decrements per iteration is a different (and here, non-terminating
    # in the way this idiom is meant to be read) shape -- must not be
    # silently folded into the single-decrement desugaring.
    code = 'int f(int x){int acc=0; for(size_t i=3;i-->0;--i){acc+=1;} return acc;}'
    with pytest.raises(state.Unsupported):
        prove(code)


def test_postfix_decrement_condition_on_carried_in_variable_still_declines():
    # The variable is not declared fresh in this loop's own init, so the
    # discarded-on-exit argument the desugaring relies on does not hold;
    # this shape must still decline rather than silently drop the true
    # wrap-on-exit value.
    code = ('static int g(size_t i){int acc=0; while(i-->0){acc+=1;} return acc;} '
            'int f(int x){return g(3);}')
    with pytest.raises(state.Unsupported):
        prove(code)


def test_postfix_decrement_condition_wrong_comparison_still_declines():
    code = 'int f(int x){int acc=0; for(size_t i=3;i--!=0;){acc+=1;} return acc;}'
    with pytest.raises(state.Unsupported):
        prove(code)
