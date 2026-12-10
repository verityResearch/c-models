"""Comma-loop steps retain C source order after the body.

Only the existing distinct-variable single-step forms are accepted; continue
and unsupported forms still decline. Dependencies between steps must observe
the preceding writes, including overflow and the induction variable update.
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


def test_pointer_cursor_with_parallel_index_proves():
    code = '''
int f(int x) {
    int vals[4];
    for (size_t k = 0; k < 4; ++k) vals[k] = (int)k + 1;
    const int *p = vals;
    const int *const end = p + 4;
    size_t i = 0;
    long total = 0;
    for (const int *q = p; q < end; ++q, ++i) {
        total += p[i] + *q;
    }
    return (int)total;
}
'''
    assert bounds(code) == (20, 20)


def test_scalar_induction_with_strided_companion_proves():
    code = 'int f(int x){int i; int j = 0; for (i = 0; i < 4; i++, j += 2) { } return j;}'
    assert bounds(code) == (8, 8)


def test_break_skips_the_trailing_step_exactly_as_in_c():
    code = 'int f(int x){int j = 0; for (int i = 0; i < 4; ++i, ++j) { if (i == 2) break; } return j;}'
    assert bounds(code) == (2, 2)


def test_body_continue_declines():
    code = 'int f(int x){int j = 0; for (int i = 0; i < 4; ++i, ++j) { if (i == 1) continue; } return j;}'
    with pytest.raises(state.Unsupported, match='unsupported loop control'):
        prove(code)


def test_repeated_variable_in_the_step_declines():
    code = 'int f(int x){int j = 0; for (int i = 0; i < 4; ++i, ++i) { j += 1; } return j;}'
    with pytest.raises(state.Unsupported, match='unsupported loop control'):
        prove(code)


def test_step_not_naming_the_induction_variable_declines():
    code = 'int f(int x){int j = 0; int k = 0; for (int i = 0; i < 4; ++j, ++k) { i += 1; } return j;}'
    with pytest.raises(state.Unsupported, match='unsupported loop control'):
        prove(code)


def test_unsupported_step_form_declines():
    code = 'int f(int x){int j = 0; for (int i = 0; i < 4; i = i + 1, ++j) { } return j;}'
    with pytest.raises(state.Unsupported, match='unsupported loop control'):
        prove(code)


@pytest.mark.parametrize(('step', 'expected'), [
    ('++i, j += i', 10),
    ('j += i, ++i', 6),
    ('j += i, ++i, k += i', 610),
    ('++i, j += i, k += j', 1020),
])
def test_comma_step_preserves_left_to_right_dependencies(step, expected):
    code = ('int f(int x){int j=0;int k=0;'
            'for(int i=0;i<4;' + step + '){}'
            'return ' + ('j*100+k;' if 'k +=' in step else 'j;') + '}')
    assert bounds(code) == (expected, expected)


def test_comma_step_detects_overflow_after_induction_increment():
    code = ('int f(int x){int j=1;'
            'for(int i=2147483646;i<2147483647;++i,j+=i){}return j;}')
    with pytest.raises(state.Overflow):
        prove(code)


def test_break_skips_all_ordered_comma_steps():
    code = 'int f(int x){int j=0;for(int i=0;i<4;++i,j+=i){if(i==2)break;}return j;}'
    assert bounds(code) == (3, 3)
