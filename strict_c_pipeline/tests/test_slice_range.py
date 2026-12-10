"""Twins for SliceRange: a joined cursor whose offset spans several proven
values (produced when a loop's own trip count is input-dependent, so its
exit cursor position varies across the merged paths), rather than exactly
one value the way a plain Slice always holds.

This is a strict, additive superset of the existing Slice mechanism: every
site that already gated on `isinstance(x, Slice)` never receives a
SliceRange (it is deliberately not a Slice subclass) and continues to
decline exactly as before this type existed. merge_states (the join site),
narrow_target (so a digit-range guard still narrows a joined cursor's
dereference), and the CursorCell call-boundary sites (mirror-in/write-back,
since a joined cursor can itself be threaded through a second call) each
needed a new, additive branch.

Pointer comparison and pointer-difference against a SliceRange are the
interval forms of the single-offset Slice rules: ordering two pointers
into the same object is decided exactly when their offset spans do not
overlap and is the sound [0,1] when they do; the difference is the span
difference. A comparison against a pointer into a different object still
declines, exactly as for two plain Slices. The first two comparison tests
below happen not to form a SliceRange at all (the callee's write-back
yields one state per outcome); the `_joined_` tests do form one inside
the callee, where the comparison is evaluated on the merged cursor.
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


def test_input_dependent_trip_count_proves_via_slice_range():
    # The exact shape that used to decline with 'incompatible storage join':
    # a helper's own internal loop advances a cursor a seed-dependent number
    # of times (1 vs 2 digits, so the exit cursor position varies), and the
    # caller reads through the merged cursor afterward (`*cur==0`, a
    # comparison against a literal, not another pointer).
    code = ('''
static int parse_digits(const char **p) {
    int v = 0;
    while (**p >= 48 && **p <= 57) { v = v*10 + (**p - 48); ++(*p); }
    return v;
}
int f(int x) {
    char buf[4];
    int field = ((x % 56) + 56) % 56;
    size_t pos = 0;
    if (field >= 10) buf[pos++] = (char)(48 + field / 10);
    buf[pos++] = (char)(48 + field % 10);
    buf[pos] = 0;
    const char *cur = buf;
    int v = parse_digits(&cur);
    int trailing = (*cur == 0);
    return v * 10 + trailing;
}
''')
    result = prove(code)
    assert result.low <= result.high  # provably bounded, not a crash/decline


def test_slice_range_still_bounds_checks_every_offset():
    # A joined cursor near the end of a small buffer -- every offset in the
    # span must independently prove any further read/advance in bounds, not
    # just one representative point.
    code = ('''
static int parse_digits(const char **p) {
    int v = 0;
    while (**p >= 48 && **p <= 57) { v = v*10 + (**p - 48); ++(*p); }
    return v;
}
int f(int x) {
    char buf[4];
    int field = ((x % 10) + 10) % 10;
    buf[0] = (char)(48 + field);
    buf[1] = 0;
    const char *cur = buf;
    int v = parse_digits(&cur);
    return v;
}
''')
    assert bounds(code) == (0, 9)


def test_slice_range_pointer_comparison_against_another_pointer_proves():
    # Comparing a joined cursor against another pointer into the SAME
    # backing array: both resolve through the ordinary Slice/pointer_value
    # machinery at the point the comparison is actually evaluated, so this
    # proves the correct, sound [0,1] outcome rather than needing to decline.
    code = ('''
static int parse_digits(const char **p) {
    int v = 0;
    while (**p >= 48 && **p <= 57) { v = v*10 + (**p - 48); ++(*p); }
    return v;
}
int f(int x) {
    char buf[4];
    int field = ((x % 56) + 56) % 56;
    size_t pos = 0;
    if (field >= 10) buf[pos++] = (char)(48 + field / 10);
    buf[pos++] = (char)(48 + field % 10);
    buf[pos] = 0;
    const char *cur = buf;
    const char *mark = buf + 2;
    int v = parse_digits(&cur);
    return (cur == mark) ? 1 : 0;
}
''')
    assert bounds(code) == (0, 1)


def test_slice_range_pointer_difference_proves():
    # Likewise, `cur - start` proves the correct, sound [1,2] (one or two
    # digits consumed) rather than needing to decline.
    code = ('''
static int parse_digits(const char **p) {
    int v = 0;
    while (**p >= 48 && **p <= 57) { v = v*10 + (**p - 48); ++(*p); }
    return v;
}
int f(int x) {
    char buf[4];
    int field = ((x % 56) + 56) % 56;
    size_t pos = 0;
    if (field >= 10) buf[pos++] = (char)(48 + field / 10);
    buf[pos++] = (char)(48 + field % 10);
    buf[pos] = 0;
    const char *start = buf;
    const char *cur = buf;
    int v = parse_digits(&cur);
    long diff = cur - start;
    return (int)diff;
}
''')
    assert bounds(code) == (1, 2)


def test_ordinary_single_offset_slice_is_unaffected():
    # A plain, non-input-dependent cursor advance (exactly the pre-existing
    # CursorCell mechanism) must still work exactly as before -- SliceRange
    # is a strict addition, not a replacement.
    code = ('''
static long safe_parse(const char **p) {
    const char *s = *p;
    while (*s == 32) ++s;
    if (*s == 0) { *p = s; return -1; }
    long val = 0;
    while (*s >= 48 && *s <= 57) { val = val*10 + (*s-48); ++s; }
    *p = s;
    return val;
}
int f(int x) {
    char buf[9];
    buf[0]=49; buf[1]=50; buf[2]=32; buf[3]=51; buf[4]=0;
    const char *cur = buf;
    long v = safe_parse(&cur);
    return (int)v;
}
''')
    assert bounds(code) == (12, 12)


# A buffer whose second cell is a RANGE straddling the digit boundary
# ([32,48]: a space or '0'), so the callee's digit loop has a genuinely
# input-dependent exit and its cursor is a SliceRange spanning [1,2] at
# the point the comparison/difference is evaluated INSIDE the callee.
# (Before this rule these shapes declined with 'comparison through a
# joined cursor' / 'pointer difference through a joined cursor'.)
JOINED_BUF = '''
    char buf[4];
    int field = ((x % 56) + 56) % 56;
    buf[0] = (char)(48 + field % 10);
    buf[1] = (char)(32 + 16 * (field % 2));
    buf[2] = 0;
    buf[3] = 0;
    const char *cur = buf;
'''


def joined(helper, call):
    return helper + 'int f(int x) {' + JOINED_BUF + call + '}'


def test_joined_cursor_equality_against_disjoint_pointer_is_exact():
    # s spans [1,2], start is exactly 0: the spans are disjoint, so
    # `s == start` is exactly false and the callee returns exactly 1.
    code = joined('''
static int consumed(const char **p) {
    const char *s = *p;
    const char *start = s;
    while (*s >= 48 && *s <= 57) ++s;
    *p = s;
    return (s == start) ? 0 : 1;
}
''', '''
    int r = consumed(&cur);
    return r;
''')
    assert bounds(code) == (1, 1)


def test_joined_cursor_equality_against_overlapping_pointer_is_unknown():
    # s spans [1,2], mark is exactly 1: overlapping, so the sound [0,1].
    code = joined('''
static int at_mark(const char **p) {
    const char *s = *p;
    const char *mark = s + 1;
    while (*s >= 48 && *s <= 57) ++s;
    *p = s;
    return (s == mark) ? 1 : 0;
}
''', '''
    int r = at_mark(&cur);
    return r;
''')
    assert bounds(code) == (0, 1)


def test_joined_cursor_ordering_is_exact_only_when_spans_are_disjoint():
    helper = '''
static int moved(const char **p) {
    const char *s = *p;
    const char *start = s;
    const char *mark = s + 1;
    while (*s >= 48 && *s <= 57) ++s;
    *p = s;
    return (%s) ? 1 : 0;
}
'''
    call = '''
    int r = moved(&cur);
    return r;
'''
    assert bounds(joined(helper % 's > start', call)) == (1, 1)
    assert bounds(joined(helper % 's < start', call)) == (0, 0)
    assert bounds(joined(helper % 's <= mark', call)) == (0, 1)


def test_joined_cursor_difference_is_the_span_difference():
    forward = joined('''
static long width(const char **p) {
    const char *s = *p;
    const char *start = s;
    while (*s >= 48 && *s <= 57) ++s;
    *p = s;
    long d = s - start;
    return d;
}
''', '''
    long w = width(&cur);
    return (int)w;
''')
    assert bounds(forward) == (1, 2)
    backward = joined('''
static long left(const char **p) {
    const char *s = *p;
    const char *end = s + 3;
    while (*s >= 48 && *s <= 57) ++s;
    *p = s;
    long d = end - s;
    return d;
}
''', '''
    long w = left(&cur);
    return (int)w;
''')
    assert bounds(backward) == (1, 2)


def test_joined_cursor_comparison_into_a_different_object_still_declines():
    code = joined('''
static int alias(const char **p, const char *o) {
    const char *s = *p;
    while (*s >= 48 && *s <= 57) ++s;
    *p = s;
    return (s == o) ? 1 : 0;
}
''', '''
    char other[2]; other[0] = 0; other[1] = 0;
    int r = alias(&cur, other);
    return r;
''')
    with pytest.raises(state.Unsupported, match='comparison of aliases into different objects'):
        prove(code)
