"""Gap family: pycparser parse failure on compiler-active uint16_t text.

Positive fixture is reduced from historic row
0019cd6f2365... (sanitize_status_23703): uint16_t locals, a uint16_t-returning
helper and ``seed & 0xFFFF`` on the full signed-int domain. The refutation
twins differ minimally and have a concrete overflowing input, so they must
never be cleared.
"""
from unittest.mock import patch

import pytest

from src.verification import forced_edge_state as state

HELPER = '''
static uint16_t sanitize_status_1(uint16_t status) {
    uint16_t spurious = (uint16_t)(0x5C9Cu);
    return (uint16_t)(status & (uint16_t)~spurious);
}
'''

POSITIVE = HELPER + '''
int f_1(int seed) {
    uint16_t s = (uint16_t)(seed & 0xFFFF);
    uint16_t status = sanitize_status_1(s);
    return status * 32767;
}
'''

# 0xFFFF & ~0x5C9C == 41827; 41827 * 65535 > INT_MAX at seed == 41827.
TWIN_WIDE_FACTOR = POSITIVE.replace('status * 32767', 'status * 65535')

# A nonnegative mask that keeps INT_MAX: seed == INT_MAX overflows the + 1.
TWIN_WIDE_MASK = '''
int f_1(int seed) {
    int m = seed & 0x7FFFFFFF;
    return m + 1;
}
'''


def prove(code, name='f_1'):
    with patch('subprocess.Popen', side_effect=AssertionError('native forbidden')):
        return state.prove_function_state(code, name)


def test_uint16_row_shape_now_proves():
    result = prove(POSITIVE)
    assert result is not None
    assert result['return_bounds'] == [0, 41827 * 32767]


@pytest.mark.parametrize('code', [TWIN_WIDE_FACTOR, TWIN_WIDE_MASK])
def test_overflowing_twins_stay_refused(code):
    try:
        result = prove(code)
    except (state.Unsupported, state.Overflow):
        return
    assert result is None


def test_signed_and_with_mask_bounds_by_mask():
    code = 'int f_1(int seed) { int m = seed & 0x7FFFFFFE; return m + 1; }'
    assert prove(code)['return_bounds'] == [1, 0x7FFFFFFF]


def test_both_negative_and_operands_still_refused():
    code = 'int f_1(int seed) { int m = seed & (seed - 1 + 1); return m; }'
    try:
        result = prove(code)
    except (state.Unsupported, state.Overflow):
        return
    assert result is None


def test_uint16_is_not_a_byte_cursor_or_a_short_spelling():
    with pytest.raises(state.Unsupported):
        state.parsed_functions('typedef unsigned short uint16_t;\nint f_1(int x) { return x; }')
    code = 'int f_1(int seed) { unsigned short s = (unsigned short)seed; return s; }'
    try:
        result = prove(code)
    except state.Unsupported:
        return
    assert result is None
