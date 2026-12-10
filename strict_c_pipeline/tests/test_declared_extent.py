"""D-20261002-16 policy 2: pointer roots under an owner-declared maximum extent.

Without a declared cap, `const char *s` and `const T *a, size_t n` roots stay
refused. Under a cap K a string has length [0, K] in a length+1 byte object and
a counted array has n in [0, K] full-domain elements; the cap is recorded in
the proof evidence. Each positive fixture has a refutation twin.
"""
from unittest.mock import patch

import pytest

from src.verification import forced_edge_state as state

K = 4096

COUNTER = """
int count(const char *s) {
    int n = 0;
    size_t i = 0;
    while (s[i] != '\\0') { ++n; ++i; }
    return n;
}
"""
# Twin: the same counter, then arithmetic that overflows within the cap.
COUNTER_CUBE = COUNTER.replace('return n;', 'return n * n * n;')

ARENA = """
struct Block { int stamp; int in_use; int next; };
int f(const int *cmds, size_t n_cmds) {
    size_t nblk = (size_t)4;
    struct Block *arena = malloc(nblk * sizeof *arena);
    if (arena == ((void *)0)) { return -1; }
    for (size_t i = 0; i < nblk; ++i) {
        arena[i].stamp = 0;
        arena[i].in_use = 0;
        arena[i].next = (i + 1 < nblk) ? (int)(i + 1) : -1;
    }
    int head = 0;
    int seq = 0;
    int live = 0;
    for (size_t i = 0; i < n_cmds; ++i) {
        if (cmds[i] == 1) {
            if (head != -1) {
                int blk = head;
                head = arena[blk].next;
                arena[blk].in_use = 1;
                arena[blk].stamp = seq % 47;
                seq = (seq + 1) % 47;
                ++live;
            }
        } else {
            int rel = -1;
            for (size_t b = 0; b < nblk; ++b) {
                if (arena[b].in_use) { rel = (int)b; break; }
            }
            if (rel >= 0) {
                arena[rel].in_use = 0;
                arena[rel].next = head;
                head = rel;
                --live;
            }
        }
    }
    int checksum = 0;
    for (size_t b = 0; b < nblk; ++b) {
        if (arena[b].in_use) {
            checksum = (checksum + arena[b].stamp) % 47;
        }
    }
    free(arena);
    return live * 1000 + checksum;
}
"""
# Twin: `live * 1000000` overflows int once live can reach 4096.
ARENA_OVERFLOW = ARENA.replace('return live * 1000 + checksum;', 'return live * 1000000 + checksum;')


def prove(code, name, extent=None):
    with patch('subprocess.Popen', side_effect=AssertionError('native forbidden')):
        return state.prove_function_state(code, name, declared_extent=extent)


@pytest.fixture(autouse=True)
def no_ambient_extent(monkeypatch):
    monkeypatch.delenv(state.DECLARED_EXTENT_ENV, raising=False)


def test_string_counter_proves_under_declared_cap_with_recorded_evidence():
    result = prove(COUNTER, 'count', K)
    assert result is not None
    assert result['return_bounds'] == [0, K]
    assert result['scope'] == 'complete_supported_function_declared_extent_domain'
    assert result['declared_extent'] == {
        'max_extent': K, 'decision': 'D-20261002-16',
        'roots': [{'parameter': 's', 'shape': 'nul_terminated_string', 'length': [0, K],
                   'object_bytes': 'length+1', 'element_kind': 'char'}]}
    assert result['domains'] == ['pointer']


def test_string_counter_unset_cap_stays_refused():
    assert prove(COUNTER, 'count') is None


def test_env_declaration_is_read_and_invalid_values_mean_unset(monkeypatch):
    monkeypatch.setenv(state.DECLARED_EXTENT_ENV, str(K))
    assert prove(COUNTER, 'count')['declared_extent']['max_extent'] == K
    for value in ('', '0', '-5', 'abc', '4096.0'):
        monkeypatch.setenv(state.DECLARED_EXTENT_ENV, value)
        assert prove(COUNTER, 'count') is None, value


def test_twin_overflow_within_cap_stays_refused():
    assert prove(COUNTER_CUBE, 'count', K) is None
    assert prove(COUNTER_CUBE, 'count') is None


def test_huge_cap_refuses_rather_than_assuming_a_short_string():
    # `original * 2` is fine for short strings but the loop cannot be followed
    # to a 2**31 cap; capacity refuses instead of truncating the domain.
    code = COUNTER.replace('return n;', 'return n * 2;')
    assert prove(code, 'count', 1 << 31) is None


@pytest.mark.parametrize('code', [
    'int f(const char *s) { return s[1]; }',
    'int f(const char *s) { if (s[0] != 0) { return s[2]; } return 0; }',
    'int f(const char *s) { if (s[0] == 0) { return s[1]; } return 0; }',
    'int f(const char *s) { int n = 0; while (s[n]) { n += 2; } return n; }',
    'int f(char *s) { return s[0]; }',
    'int f(const char *s) { const char *t = s; return t[0] == 0; }',
    'static int g(const char *b) { return b[5]; }\nint f(const char *s) { return g(s); }',
    'int f(const char *s, int n) { (void)n; return s[0] == 0; }',
])
def test_string_refutations(code):
    assert prove(code, 'f', K) is None


@pytest.mark.parametrize('code', [
    'int f(const char *s) { if (s[0] != 0) { return s[1]; } return 0; }',
    'int f(const char *s) { int n = 0; while (s[n] && s[n + 1]) { n += 2; } return n; }',
    'int f(const char *s) { return *s == 0; }',
])
def test_string_guarded_reads_prove(code):
    assert prove(code, 'f', K) is not None
    assert prove(code, 'f') is None


def test_counted_array_arena_row_shape_proves_under_declared_cap():
    result = prove(ARENA, 'f', K)
    assert result is not None
    assert result['return_bounds'] == [-(K - 1) * 1000, K * 1000 + 46]
    root = result['declared_extent']['roots'][0]
    assert root == {'parameter': 'cmds', 'shape': 'counted_array', 'count_parameter': 'n_cmds',
                    'count': [0, K], 'element_kind': 'int',
                    'element_domain': [-(1 << 31), (1 << 31) - 1]}
    assert result['domains'] == ['pointer', 'size_t']


def test_counted_array_unset_cap_and_overflow_twin_stay_refused():
    assert prove(ARENA, 'f') is None
    assert prove(ARENA_OVERFLOW, 'f', K) is None


@pytest.mark.parametrize('code', [
    'int f(const int *a, size_t n) { return a[0] % 3; }',
    'int f(const int *a, size_t n) { int t = 0; for (size_t i = 0; i <= n; ++i) { t = (t + a[i] % 7) % 7; } return t; }',
    'int f(const int *a, size_t n) { int t = 0; for (size_t i = 0; i < n; ++i) { t = t + a[i]; } return t; }',
    'int f(const int *a, size_t n) { n = n + 1; int t = 0; for (size_t i = 0; i < n; ++i) { t = (t + a[i] % 7) % 7; } return t; }',
    'int f(const int *a, size_t n) { int t = 0; { size_t n = 5; for (size_t i = 0; i < n; ++i) { t = (t + a[i] % 7) % 7; } } return t; }',
    'int f(int *a, size_t n) { int t = 0; for (size_t i = 0; i < n; ++i) { t = (t + a[i] % 7) % 7; } return t; }',
    'int f(const int *a, size_t n) { int m = (int)n; return m * m * m; }',
    'int f(const int *a, size_t n) { if (n > 0) return *(a + 3) % 2; return 0; }',
    'static int g(const int *b, size_t k) { return k ? b[5] : 0; }\nint f(const int *a, size_t n) { return g(a, n); }',
    'int f(const int *a, size_t n) { const int *b = a; if (n > 0) return b[0] % 2; return 0; }',
])
def test_counted_array_refutations(code):
    assert prove(code, 'f', K) is None


@pytest.mark.parametrize('code', [
    'int f(const int *a, size_t n) { if (n > 0) return a[0] % 3; return 0; }',
    'int f(const int *a, size_t n) { int t = 0; for (size_t i = 0; i < n; ++i) { t = (t + a[i] % 7) % 7; } return t; }',
])
def test_counted_array_guarded_reads_prove(code):
    assert prove(code, 'f', K) is not None
    assert prove(code, 'f') is None


def test_scalar_roots_are_unchanged_by_a_declared_cap():
    code = 'int f(int x) { return x % 5; }'
    assert prove(code, 'f', K) == prove(code, 'f')
