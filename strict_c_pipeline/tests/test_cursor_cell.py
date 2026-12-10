"""Twins for a borrowed CURSOR passed by address (`&cur`) to a helper taking
a pointer-to-pointer over a const-qualified element kind (`const char **p`),
as opposed to array_effect_declaration's existing PointerCell (which mirrors
an array BLOCK, so `*p` means "the array"; a CursorCell's mirrored local
holds the caller's own pointer VALUE directly, so `*p` means "the current
position").

Scoped narrowly to a const pointee (the callee can move the cursor but never
write through it) -- array_effect_declaration requires the pointee-of-pointee
to be const-qualified before a Slice-held argument is even considered.

IMPORTANT FINDING, not closed by this arc: every real corpus row this session
investigated for this gap (f_17819, f_45886, f_87496, f_27044, f_79219,
f_41500, f_97448) has a cursor-advancing helper whose OWN internal loop's
trip count is genuinely INPUT-DEPENDENT (e.g. parsing a 1-digit versus a
2-digit token stops the cursor at a different offset for different seeds).
Merging that loop's two differing-trip-count exit paths needs an interval-
valued Slice offset -- Slice can only ever hold ONE exact offset, never a
range -- so this still declines ('incompatible storage join') downstream of
this arc's own mechanism. That mechanism is verified working completely end
to end for every OTHER shape tried: a call reached by straight-line code, a
callee whose internal loop has a fixed or seed-independent trip count, two
sequential calls with no loop between them, and a caller-side loop calling
the helper repeatedly when each call's own trip count is fixed. The
remaining limitation is specifically "a loop whose exit offset is a
genuine function of the input domain", not "any loop" or "any repeated
call" in the program. Interval-valued Slice offsets are a separate, much
larger representation change (would touch array_access, assign,
pointer_value, pointer_alias, and every comparison/join site that already
assumes an exact offset) -- out of scope here, reported honestly rather
than claimed as a row closure.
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


def test_cursor_cell_single_step_parse_proves():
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


def test_cursor_cell_advance_without_a_loop_proves():
    # No while loop inside the callee -- a single, exact-offset advance.
    # Confirms the mechanism itself (parameter binding, *p read, *p write,
    # ++(*p), write-back to the caller) end to end, isolated from the
    # separate loop/interval-offset limitation documented above.
    code = ('''
static int peek_and_advance(const char **p) {
    int v = **p;
    ++(*p);
    return v;
}
int f(int x) {
    char buf[3];
    buf[0]=65; buf[1]=66; buf[2]=0;
    const char *cur = buf;
    int first = peek_and_advance(&cur);
    int second = *cur;
    return first * 1000 + second;
}
''')
    assert bounds(code) == (65066, 65066)


def test_cursor_cell_write_back_is_visible_to_a_second_call():
    # Confirms the caller's variable is correctly rebound after return (not
    # left aliased to the callee's own local mirror), by calling the helper
    # twice in sequence and checking the second call starts from the first
    # call's advanced position.
    code = ('''
static int peek_and_advance(const char **p) {
    int v = **p;
    ++(*p);
    return v;
}
int f(int x) {
    char buf[3];
    buf[0]=65; buf[1]=66; buf[2]=0;
    const char *cur = buf;
    int first = peek_and_advance(&cur);
    int second = peek_and_advance(&cur);
    return first * 1000 + second;
}
''')
    assert bounds(code) == (65066, 65066)


def test_cursor_cell_requires_const_pointee():
    # A mutable (non-const) char** pointee is out of scope for this arc --
    # must still decline, not silently admit write-through-cursor.
    code = ('''
static void bump(char **p) { ++(*p); }
int f(int x) {
    char buf[2];
    buf[0]=65; buf[1]=0;
    char *cur = buf;
    bump(&cur);
    return (int)*cur;
}
''')
    with pytest.raises(state.Unsupported):
        prove(code)


def test_cursor_cell_two_sequential_calls_prove():
    # Straight-line code (no branch or loop between the two calls) needs no
    # state join at all, so this is NOT the loop limitation below -- it
    # confirms write-back correctly threads through a second call.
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
    long v1 = safe_parse(&cur);
    long v2 = safe_parse(&cur);
    return (int)(v1+v2);
}
''')
    # v1 parses "12" -> 12, cursor lands on buf[3]='3'. v2 parses "3" -> 3.
    assert bounds(code) == (15, 15)


def test_cursor_cell_loop_advance_proves():
    # A loop calling the cursor-advancing helper repeatedly DOES prove --
    # the append_storage/relational grouping machinery groups loop-iteration
    # states by cell-definedness (or, absent that, by exact equality),
    # which happens to coincide here since the same fixed literal buffer
    # content makes each iteration's cursor Slice land on the SAME concrete
    # offset every time this function is called (no seed-dependent content
    # affecting where the cursor stops) -- confirming the mechanism handles
    # the general call-inside-a-loop shape, not just straight-line code.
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
    long total = 0;
    for (int i = 0; i < 2; ++i) {
        long v = safe_parse(&cur);
        if (v < 0) break;
        total += v;
    }
    return (int)total;
}
''')
    assert bounds(code) == (15, 15)


def test_cursor_cell_variable_digit_count_still_declines_honestly():
    # The real, precise remaining limitation, isolated to its minimal
    # shape (matches every real corpus row this session traced for this
    # gap, e.g. f_87496's parse_field_87496): the CALLEE's own internal
    # loop's trip count is genuinely INPUT-dependent (1 digit vs 2 digits
    # stops the cursor at a different offset for different x) -- merging
    # that loop's two differing-trip-count exit paths needs an interval-
    # valued Slice offset, which Slice cannot represent (exactly one
    # offset, never a range). Must still decline (not silently produce an
    # unsound bound) -- this is the actual boundary of what this arc
    # closes (a fixed or provably-single trip count) versus what it does
    # not (a genuinely input-dependent one).
    code = ('''
static int parse_digits(const char **p) {
    int v = 0;
    while (**p >= 48 && **p <= 57) { v = v*10 + (**p - 48); ++(*p); }
    return v;
}
int f(int x) {
    char buf[8];
    size_t n = 5;
    size_t pos = 0;
    for (size_t i = 0; i < n; ++i) {
        int field = ((((x % 56) + 56) % 56 + (int)i * 4 + 2) % 56);
        if (field >= 10) buf[pos++] = (char)(48 + field / 10);
        buf[pos++] = (char)(48 + field % 10);
    }
    buf[pos] = 0;
    const char *cur = buf;
    int v = parse_digits(&cur);
    return v;
}
''')
    with pytest.raises(state.Unsupported):
        prove(code)
