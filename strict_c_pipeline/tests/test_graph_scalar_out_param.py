"""Twins for a borrowed scalar out-parameter (`int *ok`) on a GraphProof call
-- a struct-pointer-returning helper (e.g. a linked-list push that also
reports malloc failure through a second, scalar, out-parameter) previously
had no path to bind `&ok` at all: GraphProof's own invoke()/execute() (used
whenever any struct in the translation unit has a pointer field) evaluated
every argument generically through self.expr(), which has no case for a
bare `&ID`, and the base engine's array_effect_declaration (which already
supports exactly this shape) is never reached, since GraphProof's
delegation-eligibility gate requires ALL pointer parameters be numeric/char
-- a struct-pointer `head` parameter disqualifies the whole call.

The fix is scoped narrowly to a bare `&ID` argument naming a currently-
Bounds-valued local, matched against a NUMERIC_KINDS pointer parameter --
everything else (including the struct-pointer parameters on the SAME call)
still goes through the unmodified, pre-existing path. Opt-in per call site:
execute()'s (value, heap, out_values) return shape only ever carries a
non-None third element when out-parameters were actually requested for
THAT call; every other caller of execute()/invoke() throughout the file
(the overwhelming common case) is unaffected.

A path that never writes *ok (a real, common shape -- the callee only
reports failure through it, leaving it untouched on success) correctly
retains the CALLER's original pre-call value on that path, not an
uninitialized one -- verified explicitly below, not assumed.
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


PUSH_HELPER = '''
struct Node { int value; struct Node *next; };
static struct Node *push(struct Node *head, int value, int *ok) {
    struct Node *node = malloc(sizeof *node);
    if (node == 0) { *ok = 0; return head; }
    node->value = value;
    node->next = head;
    return node;
}
'''


def test_scalar_out_param_write_on_failure_path_proves():
    # ok starts at a distinctive value; the malloc-failure path writes 0,
    # the success path never touches it (retains 99) -- both are reachable
    # under the full domain, so the result is exactly [0, 99], not a wider
    # or narrower range.
    code = PUSH_HELPER + '''
int f(int x) {
    struct Node *head = 0;
    int ok = 99;
    head = push(head, 7, &ok);
    int result = ok;
    if (head) free(head);
    return result;
}
'''
    assert bounds(code) == (0, 99)


def test_scalar_out_param_unwritten_path_retains_callers_value():
    code = PUSH_HELPER + '''
int f(int x) {
    struct Node *head = 0;
    int ok = 42;
    head = push(head, 7, &ok);
    if (head == 0) return ok;
    free(head);
    return -1;
}
'''
    # The success path returns -1 (unconditionally, after free); the
    # failure path returns ok, which push() itself sets to exactly 0 right
    # before returning with head unchanged -- never the caller's original
    # 42, confirming the WRITE side (not just the unwritten-retains-
    # original side the other twins cover) also behaves correctly.
    assert bounds(code) == (-1, 0)


def test_scalar_out_param_used_as_the_main_return_value_proves():
    code = PUSH_HELPER + '''
int f(int x) {
    struct Node *head = 0;
    int ok = 1;
    head = push(head, x, &ok);
    int result = ok ? head->value : -1;
    if (head) free(head);
    return result;
}
'''
    assert prove(code) is not None


def test_plain_graph_call_without_out_param_is_unaffected():
    code = PUSH_HELPER + '''
int f(int x) {
    struct Node *head = 0;
    int ok = 1;
    struct Node *node = malloc(sizeof *node);
    if (node) { node->value = x; node->next = 0; head = node; }
    if (head) free(head);
    return ok;
}
'''
    assert bounds(code) == (1, 1)
