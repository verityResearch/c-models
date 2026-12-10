"""D-20261002-16 policy 1: static helpers adjudicated by proven roots.

A file-local helper whose every call site is inside a root the state proof
proved skips its own standalone full-domain audit. External linkage, an
escaped address, or any unproven caller keeps the standalone audit.
"""
import shutil

import pytest

from src.verification import forced_edge_audit as audit
from src.verification.forced_edge_state import proof_adjudicated_helpers

ROOT = '''
static inline int clamp_hi(int v) {
    return v > 8 ? 8 : v;
}

static inline int wrapadd(int a, int b) {
    return (a + b) % 36;
}

int f(int x) {
    int xm = ((x % 36) + 36) % 36;
    int acc = clamp_hi(xm);
    for (int i = 0; i < 8; ++i) {
        acc = wrapadd(acc, clamp_hi((xm + i * 4 + 8) % 36));
    }
    return acc;
}
'''

# Twin: a second external root passes raw arguments, and its proof fails.
UNPROVEN_CALLER = ROOT + '''
int g(int a, int b) {
    return wrapadd(a, b);
}
'''

EXTERNAL_HELPER = ROOT.replace('static inline int wrapadd', 'int wrapadd')

ADDRESS_TAKEN = ROOT + '''
int h(int x) {
    int (*op)(int, int) = wrapadd;
    return op(x, 1) + wrapadd(x % 4, 1);
}
'''

TRANSITIVE = '''
static int inner(int a, int b) { return a + b; }
static int middle(int a) { return inner(a, 1); }
int f(int x) { return middle(x % 100); }
'''

TRANSITIVE_UNPROVEN = TRANSITIVE + 'int g(int x) { return middle(x); }\n'

RECURSIVE = '''
static int down(int n, int a) { return n <= 0 ? a : down(n - 1, a + 1); }
int f(int x) { return down(x % 4, 0); }
'''


def test_helpers_only_called_from_a_proven_root_are_adjudicated():
    # clamp_hi is proven over its own full domain, so it needs no exemption.
    assert proof_adjudicated_helpers(ROOT) == {'wrapadd'}


def test_unproven_second_root_keeps_the_helper_audit():
    assert 'wrapadd' not in proof_adjudicated_helpers(UNPROVEN_CALLER)


def test_external_linkage_keeps_the_helper_audit():
    assert 'wrapadd' not in proof_adjudicated_helpers(EXTERNAL_HELPER)


def test_address_taken_keeps_the_helper_audit():
    assert 'wrapadd' not in proof_adjudicated_helpers(ADDRESS_TAKEN)


def test_adjudication_is_transitive_only_from_proven_roots():
    assert proof_adjudicated_helpers(TRANSITIVE) == {'inner', 'middle'}
    assert proof_adjudicated_helpers(TRANSITIVE_UNPROVEN) == frozenset()


def test_recursion_reached_only_from_a_proven_root_is_adjudicated():
    assert 'down' in proof_adjudicated_helpers(RECURSIVE)


def test_recursion_also_reached_from_an_unproven_root_keeps_its_audit():
    twin = RECURSIVE + 'int g(int n) { return down(n, 0); }\n'
    assert 'down' not in proof_adjudicated_helpers(twin)


def test_dead_cycle_is_never_adjudicated():
    dead = RECURSIVE + '''
static int pong(int a) { return a + 1; }
static int ping(int a) { return a > 0 ? pong(a) : 0; }
'''
    assert {'ping', 'pong'}.isdisjoint(proof_adjudicated_helpers(dead))


def test_unparsed_source_adjudicates_nothing():
    assert proof_adjudicated_helpers('#include <x.h>\n' + ROOT) == frozenset()
    assert proof_adjudicated_helpers('static int k;' + ROOT) == frozenset()


def _audited_functions(monkeypatch, code, signature=None):
    seen = []

    def fake_parse(_code, name):
        seen.append(name)
        return None

    monkeypatch.setattr(audit, '_parse_sig', fake_parse)
    audit.forced_edge_audit(code, signature=signature)
    return seen


def test_audit_skips_adjudicated_helpers_only_with_the_gate_on(monkeypatch):
    monkeypatch.delenv('STRICT_C_STATE_PROOF', raising=False)
    assert 'wrapadd' in _audited_functions(monkeypatch, ROOT)
    monkeypatch.setenv('STRICT_C_STATE_PROOF', '1')
    assert _audited_functions(monkeypatch, ROOT) == ['clamp_hi', 'f']


def test_audit_keeps_twin_helper_target(monkeypatch):
    monkeypatch.setenv('STRICT_C_STATE_PROOF', '1')
    assert 'wrapadd' in _audited_functions(monkeypatch, UNPROVEN_CALLER)
    assert 'wrapadd' in _audited_functions(monkeypatch, ADDRESS_TAKEN)


def test_explicitly_bound_helper_keeps_its_audit(monkeypatch):
    monkeypatch.setenv('STRICT_C_STATE_PROOF', '1')
    assert _audited_functions(monkeypatch, ROOT, ['wrapadd']) == ['wrapadd']


@pytest.mark.skipif(shutil.which('gcc') is None, reason='native probe needs gcc')
def test_native_twin_still_fires_on_the_unproven_root(monkeypatch):
    monkeypatch.setenv('STRICT_C_STATE_PROOF', '1')
    findings = [f for f in audit.forced_edge_audit(UNPROVEN_CALLER) if f.get('fired')]
    assert findings and findings[0]['function'] in {'g', 'wrapadd'}
