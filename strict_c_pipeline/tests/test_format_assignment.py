"""Twins for the snprintf %d contract bound by assignment (`w = snprintf(...)`
into an already-declared int) and for plain ASCII literal text around the
single %d (`",%d"`, `"[%d]"`).

The declaration form kept its exact behaviour; the assignment form shares
the same partition by sign and digit count, the same truncation at
capacity-1 with the NUL, and the same failure state. Literal text is written
byte-exact around the digits and counted in the return value, exactly as C11
7.21.6.5 specifies; escapes, `%` conversions other than one %d, and non-ASCII
text decline.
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


HEAD = '''
int f(int x) {
    int v = ((x % 50) + 50) % 50 + 10;
    char buf[8];
    int w;
'''


def test_assignment_form_in_both_branches_counts_prefix():
    code = HEAD + '''
    if (x > 0) w = snprintf(buf, sizeof buf, "%d", v);
    else w = snprintf(buf, sizeof buf, ",%d", v);
    if (w < 0) return -1;
    return w;
}
'''
    assert bounds(code) == (-1, 3)


def test_prefix_bytes_are_written_exactly():
    code = HEAD + '''
    w = snprintf(buf, sizeof buf, "x=%d", v);
    if (w < 0) return 61;
    return buf[1];
}
'''
    assert bounds(code) == (61, 61)


def test_suffix_bytes_and_terminator_are_written_exactly():
    code = HEAD + '''
    w = snprintf(buf, sizeof buf, "%d;", v);
    if (w < 0) return 59;
    return buf[2] + buf[3];
}
'''
    assert bounds(code) == (59, 59)


def test_truncation_keeps_the_would_be_length_and_terminates():
    code = '''
int f(int x) {
    int v = ((x % 50) + 50) % 50 + 10;
    char buf[3];
    int w;
    w = snprintf(buf, sizeof buf, ",%d", v);
    if (w < 0) return 0;
    return w * 10 + buf[2];
}
'''
    assert bounds(code) == (0, 30)


def test_declaration_form_accepts_literal_text_too():
    code = '''
int f(int x) {
    int v = ((x % 50) + 50) % 50 + 10;
    char buf[8];
    int w = snprintf(buf, sizeof buf, "[%d]", v);
    if (w < 0) return 4;
    return w;
}
'''
    assert bounds(code) == (4, 4)


def test_non_int_target_declines():
    code = '''
int f(int x) {
    char buf[8];
    long w;
    w = snprintf(buf, sizeof buf, "%d", x);
    return (int)(w < 0);
}
'''
    with pytest.raises(state.Unsupported):
        prove(code)


@pytest.mark.parametrize('fmt', ['"%%%d"', '"%d\\n"', '"%d%d"', '"%s"'])
def test_other_conversions_and_escapes_decline(fmt):
    code = HEAD + f'''
    w = snprintf(buf, sizeof buf, {fmt}, v);
    return w;
}}
'''
    with pytest.raises(state.Unsupported, match='unsupported format contract'):
        prove(code)
