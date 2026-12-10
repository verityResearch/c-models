"""Twins for an unmodelled callee reached through a graph root.

The base engine's call() guards  as its very
first action and declines with 'unknown call, cycle or call depth'.
GraphProof.call() did not: it indexed self.functions[name] directly, so
any callee the analyzer does not model -- a library function, or calloc
arriving there because the record-pointer declaration branch models only
malloc -- raised a bare KeyError.

That is a crash escaping the refusal contract rather than an abstention,
the same class as the KeyError('@graph_heap') fixed in 22b7ef328. It
matters more than an imprecision: the replay harness catches Unsupported
and RecursionError, so an escaping KeyError would abort a census run
rather than being recorded as a declined row. A verifier must decline,
never fault.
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


GRAPH = 'struct N { int v; struct N *next; };\n'


@pytest.mark.parametrize('body, message', [
    # calloc on a record pointer: the declaration branch models only malloc,
    # so this falls through to a generic call evaluation.
    ('struct N *p = calloc(2, 16); if (p == 0) return -1; free(p); return 0;',
     'record allocation size not tied to its element'),
    # an ordinary library function the analyzer does not model
    ('struct N n; n.v = 1; n.next = 0; int r = abs(x); return r;',
     'unknown call, cycle or call depth'),
    # realloc on a record pointer, same route
    ('struct N *p = malloc(sizeof *p); if (p == 0) return -1;'
     ' struct N *q = realloc(p, 32); if (q == 0) { free(p); return -1; }'
     ' free(q); return 0;',
     'unknown call, cycle or call depth'),
])
def test_unmodelled_callee_in_a_graph_root_declines_rather_than_crashing(body, message):
    code = GRAPH + 'int f(int x) { ' + body + ' }'
    # The assertion that matters is the TYPE: before the guard each of these
    # raised KeyError, which pytest.raises(Unsupported) does not catch, so
    # these fail on the unpatched engine by erroring rather than by message.
    with pytest.raises(state.Unsupported, match=message):
        prove(code)


def test_the_base_engine_already_declined_and_is_unchanged():
    # No graph record, so StateProof handles it; it always had the guard.
    code = 'int f(int x) { int r = abs(x); return r; }'
    with pytest.raises(state.Unsupported, match='unknown call, cycle or call depth'):
        prove(code)


def test_a_modelled_graph_call_still_proves():
    # The guard must reject only callees that are genuinely absent, not
    # narrow what the graph engine can still call.
    code = GRAPH + '''
static int len(const struct N *h) {
    int c = 0;
    for (const struct N *p = h; p != 0; p = p->next) ++c;
    return c;
}
int f(int x) {
    struct N n; n.v = x % 3; n.next = 0;
    return len(&n);
}
'''
    assert bounds(code) == (1, 1)
