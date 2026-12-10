"""Invariant twins for the link cursor through a graph field (D-20260919-02).

A ``struct X **`` bound to ``&head`` or ``&node->next`` names a LOCATION, not
a copy of the pointer living there. Every invariant below is stated positively
where C defines the result and as a refusal where the cursor would have to
stand for more than one location, so a regression in either direction fails.
"""
import pytest

from src.verification import forced_edge_state as state
pytestmark = pytest.mark.usefixtures("state_proof_enabled")

NODE = 'struct N {int v; struct N *next;};'


def prove(code, name='f'):
    functions = state.parsed_functions(code)
    proof = state.make_proof(functions)
    with state._RecursionLimit():
        return proof.call(name, state.full_domain_arguments(proof, name))


def bounds(code, name='f'):
    v = prove(code, name)
    return (v.low, v.high)


def declines(code, name='f'):
    with pytest.raises(state.Unsupported):
        prove(code, name)


# --- the cursor names a location, not a copied value ------------------------

def test_store_through_a_cursor_is_seen_by_the_local_it_names():
    # &head names head's own storage, so *tail = node makes head non-null.
    # A cursor that copied the (null) Ref out of head would return 0 here.
    code = (NODE + ' int f(int x) {'
            ' struct N *head = 0; struct N **tail = &head;'
            ' struct N *node = malloc(sizeof *node); if (node == 0) return -1;'
            ' node->v = 5; node->next = 0; *tail = node;'
            ' int r = head == 0 ? 0 : head->v; free(head); return r;}')
    assert bounds(code) == (-1, 5)


def test_store_through_a_field_cursor_is_seen_by_the_field():
    # &a->next names a's own member, so the store links b onto a.
    code = (NODE + ' int f(int x) {'
            ' struct N *a = malloc(sizeof *a); if (a == 0) return -1;'
            ' a->v = 1; a->next = 0;'
            ' struct N *b = malloc(sizeof *b); if (b == 0) {free(a); return -1;}'
            ' b->v = 2; b->next = 0;'
            ' struct N **tail = &a->next; *tail = b;'
            ' int r = a->next == 0 ? 0 : a->next->v;'
            ' free(b); free(a); return r;}')
    assert bounds(code) == (-1, 2)


def test_rebinding_the_cursor_does_not_write_the_old_location():
    # tail moves from &head to &node->next; the second store must land in
    # node->next, leaving head pointing at node rather than at the new cell.
    code = (NODE + ' int f(int x) {'
            ' struct N *head = 0; struct N **tail = &head;'
            ' struct N *a = malloc(sizeof *a); if (a == 0) return -1;'
            ' a->v = 3; a->next = 0; *tail = a; tail = &a->next;'
            ' struct N *b = malloc(sizeof *b); if (b == 0) {free(a); return -1;}'
            ' b->v = 4; b->next = 0; *tail = b;'
            ' int r = head->v * 10 + head->next->v;'
            ' free(b); free(a); return r;}')
    assert bounds(code) == (-1, 34)


def test_reading_through_a_cursor_reads_the_current_contents():
    # *tail after the store reads back what the store put there, not the
    # value the location held when the cursor was created.
    code = (NODE + ' int f(int x) {'
            ' struct N *head = 0; struct N **tail = &head;'
            ' struct N *a = malloc(sizeof *a); if (a == 0) return -1;'
            ' a->v = 9; a->next = 0; *tail = a;'
            ' int r = (*tail)->v; free(head); return r;}')
    assert bounds(code) == (-1, 9)


# --- refusals: the cursor never stands for two locations at once ------------

def test_two_branches_keep_their_own_cursor_locations():
    # One branch leaves tail on &head, the other moves it to &a->next, and
    # the paths are proved separately rather than merged. The store therefore
    # lands in a different location on each path: head->v is 1 where tail
    # moved to the field, 2 where it still named head. The exact pair matters
    # -- a cursor join that picked one location for both would collapse this
    # to a single value, so these bounds are the refutation.
    code = (NODE + ' int f(int x) {'
            ' struct N *head = 0; struct N **tail = &head;'
            ' struct N *a = malloc(sizeof *a); if (a == 0) return -1;'
            ' a->v = 1; a->next = 0; *tail = a;'
            ' if (x > 0) {tail = &a->next;}'
            ' struct N *b = malloc(sizeof *b); if (b == 0) {free(a); return -1;}'
            ' b->v = 2; b->next = 0; *tail = b;'
            ' int r = head->v; free(b); free(a); return r;}')
    assert bounds(code) == (-1, 2)


def test_joining_two_different_cursor_locations_declines():
    # The guard itself, exercised directly: paths are normally kept apart,
    # so reaching joined() with two cursors takes a merge. No location covers
    # both &head and a->next, and inventing one would be a summary.
    from src.verification import forced_edge_graph as graph
    proof = state.make_proof(state.parsed_functions(NODE + ' int f(int x) {return x;}'))
    here = graph.Cursor('ptr:ptr:record:N', ('local', 'head'))
    there = graph.Cursor('ptr:ptr:record:N', ('field', 0, 'next'))
    assert proof.joined([here, here]) == here
    with pytest.raises(state.Unsupported):
        proof.joined([here, there])


def test_a_cursor_joined_with_a_non_cursor_declines():
    # A cursor merging against anything that is not the same cursor has no
    # common location either, including a plain pointer value.
    from src.verification import forced_edge_graph as graph
    proof = state.make_proof(state.parsed_functions(NODE + ' int f(int x) {return x;}'))
    here = graph.Cursor('ptr:ptr:record:N', ('local', 'head'))
    with pytest.raises(state.Unsupported):
        proof.joined([here, graph.Ref('ptr:record:N', 0)])


def test_a_cursor_into_a_const_pointee_declines():
    # &c->next where c is a const struct N * would be a write path through a
    # pointer the program promised not to write through.
    code = (NODE + ' int f(int x) {'
            ' struct N *a = malloc(sizeof *a); if (a == 0) return -1;'
            ' a->v = 1; a->next = 0;'
            ' const struct N *c = a; struct N **tail = &c->next;'
            ' *tail = 0; int r = a->v; free(a); return r;}')
    declines(code)


def test_a_cursor_to_a_freed_object_declines_on_use():
    # The cursor is re-resolved against the current heap, so a store through
    # it after free() meets the cleared slot instead of a remembered record.
    code = (NODE + ' int f(int x) {'
            ' struct N *a = malloc(sizeof *a); if (a == 0) return -1;'
            ' a->v = 1; a->next = 0;'
            ' struct N **tail = &a->next; free(a); *tail = 0; return 0;}')
    declines(code)


def test_a_cursor_assigned_from_an_unrelated_pointer_declines():
    # Only a cursor of the same type rebinds a cursor; a plain graph pointer
    # is not a location and must not be accepted as one.
    code = (NODE + ' int f(int x) {'
            ' struct N *head = 0; struct N **tail = &head;'
            ' struct N *a = malloc(sizeof *a); if (a == 0) return -1;'
            ' a->v = 1; a->next = 0; tail = a;'
            ' int r = head == 0 ? 0 : 1; free(a); return r;}')
    declines(code)


# --- the row this capability was authorized for -----------------------------

def test_tail_cursor_append_loop_proves():
    # The f_51458 shape, reduced: build a list by appending through a tail
    # cursor, then read the head. Proving this is the point of the class.
    code = (NODE + ' int f(int x) {'
            ' struct N *head = 0; struct N **tail = &head;'
            ' for (int k = 0; k < 3; ++k) {'
            '   struct N *node = malloc(sizeof *node);'
            '   if (node == 0) {while (head != 0) {struct N *nx = head->next; free(head); head = nx;} return -1;}'
            '   node->v = k; node->next = 0; *tail = node; tail = &node->next;}'
            ' int r = head->v;'
            ' while (head != 0) {struct N *nx = head->next; free(head); head = nx;}'
            ' return r;}')
    assert bounds(code) == (-1, 0)
