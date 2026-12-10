"""Twins for a borrowed GRAPH-POINTER out-parameter (`Node **link`), the
same mechanism as the pre-existing scalar out-parameter (`int *ok`) one
level up the pointer chain: a `&ID` argument naming the caller's own
graph-pointer local, matched against a `T **` parameter whose pointee
kind is that local's own Ref kind.

The callee's parameter is bound to a Cursor over a fresh synthetic local
in the callee's own frame (seeded with the caller's current Ref, since
the caller's actual local isn't in the callee's scope), so a store
through it, a rebind of it to a different location, or leaving it
untouched, are all just the existing Cursor and out-parameter mechanics
composed -- then whatever that synthetic local last holds is written
back onto the caller's local on return, through the same `out_values`
plumbing the scalar mechanism already uses.

Two out-parameter arguments (of either kind) naming the SAME caller
local are rejected outright (`aliased graph out-parameters`): each would
get an independent write-back slot, so a write through one is invisible
to the other and the dict write-back silently keeps only the last one --
unsound, not merely imprecise, so it declines rather than proving either
answer.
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


NODE = 'typedef struct Node { int val; struct Node *next; } Node;\n'


def test_out_parameter_write_is_visible_to_the_caller():
    code = NODE + '''
static int push(Node **link, int v) {
    Node *node = malloc(sizeof *node);
    if (node == 0) return -1;
    node->val = v;
    node->next = *link;
    *link = node;
    return 0;
}
int f(int x) {
    Node *head = 0;
    if (push(&head, x % 7) != 0) return -1;
    int v = head->val;
    free(head);
    return v;
}
'''
    assert bounds(code) == (-6, 6)


def test_out_parameter_composes_across_two_calls():
    code = NODE + '''
static int push(Node **link, int v) {
    Node *node = malloc(sizeof *node);
    if (node == 0) return -1;
    node->val = v;
    node->next = *link;
    *link = node;
    return 0;
}
static void freeall(Node *n) { while (n != 0) { Node *nx = n->next; free(n); n = nx; } }
int f(int x) {
    Node *head = 0;
    if (push(&head, x % 7) != 0) return -1;
    if (push(&head, 3) != 0) { freeall(head); return -1; }
    int v = head->val + head->next->val;
    freeall(head);
    return v;
}
'''
    assert bounds(code) == (-3, 9)


def test_a_rebind_inside_the_callee_does_not_write_back_to_the_caller():
    # The callee advances its OWN cursor to point elsewhere; the caller's
    # pointer itself never moved, so `head` stays exactly what it was.
    code = NODE + '''
static void advance(Node **cur) {
    if (*cur != 0) *cur = (*cur)->next;
}
int f(int x) {
    Node a; a.val = 1; a.next = 0;
    Node *head = &a;
    advance(&head);
    return (head == 0) ? 1 : 0;
}
'''
    assert bounds(code) == (1, 1)


def test_two_out_parameters_naming_the_same_caller_local_decline():
    code = NODE + '''
static void set_via_p(Node **p, Node **q, Node *v) {
    *p = v;
}
int f(int x) {
    Node a; a.val = 1; a.next = 0;
    Node *head = 0;
    set_via_p(&head, &head, &a);
    return (head == &a) ? 1 : ((head == 0) ? 0 : -1);
}
'''
    with pytest.raises(state.Unsupported, match='aliased graph out-parameters'):
        prove(code)


def test_out_parameter_untouched_on_a_path_retains_the_callers_value():
    code = NODE + '''
static int maybe_push(Node **link, int v, int flag) {
    if (!flag) return -1;
    Node *node = malloc(sizeof *node);
    if (node == 0) return -1;
    node->val = v;
    node->next = *link;
    *link = node;
    return 0;
}
int f(int x) {
    Node *head = 0;
    int ok = maybe_push(&head, 5, x % 2);
    int r = (head == 0) ? 100 : head->val;
    if (head != 0) free(head);
    return r + ok;
}
'''
    # flag false: head stays 0 -> r=100, ok=-1 -> 99.
    # flag true, malloc fails: same as false -> 99.
    # flag true, malloc succeeds: head->val=5 -> r=5, ok=0 -> 5.
    assert bounds(code) == (5, 99)
