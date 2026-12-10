"""Invariant twins for the nullable graph reference (D-20260919-03(4)).

A join of null on one path against ONE object on the other is representable
exactly, with no set of candidates to carry. `MaybeRef` is that value, and
only a dominating null check turns one back into a usable pointer.

THE SHAPE MATTERS. Every case below forces the join through a loop-exit
merge, because an `if` does not force one: the engine keeps its arms as
separate states and never has to join them, so an if-shaped case proves on
the unpatched engine too and pins nothing. A one-node list is deliberate as
well -- with two nodes the walk can end on either of them and the join is of
two DISTINCT objects, which is the candidate set and still refuses. Each of
these fails on the unpatched engine with `unresolved graph alias join`.

The refusals come first so they cannot be an afterthought, and the positives
exist so the refusals cannot be satisfied by an engine that refuses
everything.
"""
import pytest

from src.verification import forced_edge_state as state
pytestmark = pytest.mark.usefixtures("state_proof_enabled")

N = 'typedef struct N {int v; struct N *next;} N;'
# One node. The walk stops on it or runs off the end, so at the loop exit q
# is exactly "null or this one object" -- the join this mechanism represents.
WALK = (N + ' int f(int x){'
            ' N *a=malloc(sizeof *a); if(a==0) return -1; a->v=1; a->next=0;'
            ' N *q=a; while(q!=0 && q->v!=x) q=q->next;'
            ' int r=0; %s free(a); return r;}')


def prove(code, name='f'):
    functions = state.parsed_functions(code)
    proof = state.make_proof(functions)
    with state._RecursionLimit():
        return proof.call(name, state.full_domain_arguments(proof, name))


def bounds(code, name='f'):
    v = prove(code, name)
    return (v.low, v.high)


def declines(code, message, name='f'):
    with pytest.raises(state.Unsupported) as raised:
        prove(code, name)
    assert message in str(raised.value)


# --- the refusals -----------------------------------------------------------

def test_dereferencing_a_maybe_null_reference_declines():
    declines(WALK % 'r=q->v;', 'null, dangling or unknown graph dereference')


def test_freeing_a_maybe_null_reference_declines():
    # free(NULL) is legal C, but q may be the same object the caller frees
    # below, so one path is a double free. Refuse rather than choose an arm.
    declines(WALK % 'free(q);', 'invalid graph free')


# --- narrowing by a dominating check, in every spelling ---------------------

def test_a_bare_truthiness_check_narrows_it():
    assert bounds(WALK % 'if(q) r=q->v;') == (-1, 1)


def test_an_explicit_not_equal_null_check_narrows_it():
    assert bounds(WALK % 'if(q!=0) r=q->v;') == (-1, 1)


def test_a_negated_check_narrows_the_else_arm():
    # 9 on the null arm and the member on the other, so BOTH arms are
    # reachable and distinguishable: a mechanism that silently picked one
    # would collapse this to a single value.
    assert bounds(WALK % 'if(!q) r=9; else r=q->v;') == (-1, 9)


def test_an_equals_null_check_narrows_the_else_arm():
    assert bounds(WALK % 'if(q==0) r=9; else r=q->v;') == (-1, 9)


def test_the_check_alone_proves_without_any_dereference():
    assert bounds(WALK % 'if(q) r=1;') == (-1, 1)


# --- the join is only ever null against ONE object --------------------------

def test_a_comparison_against_another_pointer_does_not_narrow():
    """Narrowing is gated on the RECOGNISED shapes, not on mentioning q.

    `q != a` establishes nothing about whether q is null -- a is another
    pointer, not a null constant -- so the dereference must still decline.
    Without this, a widening that narrowed on any condition mentioning the
    pointer would prove a bound here where the engine correctly refuses.

    The negated-arm twin happens to catch the broadest form of that widening,
    but only because its two arms are distinguishable and the widening
    collapses them. A narrower widening -- one that narrowed only for
    pointer-comparison conditions -- would leave every other twin passing and
    still be unsound exactly here.
    """
    declines(WALK % 'if(q!=a) r=q->v;',
             'null, dangling or unknown graph dereference')
    declines(WALK % 'if(q==a) r=q->v;',
             'null, dangling or unknown graph dereference')


def test_a_maybe_null_reference_is_not_a_ref():
    """The fail-closed architecture itself, pinned structurally.

    MaybeRef is deliberately its own class rather than a `nullable` flag on
    Ref: it matches none of the ~22 `isinstance(value, Ref)` tests in this
    engine, so a path that has not been taught about it declines instead of
    treating a maybe-null pointer as a real object. Making it a subclass
    would turn every one of those sites into an accepting site at once.

    The two soundness twins above do catch that mutation, but only through
    behaviour, and behaviour depends on a program shape that still forces the
    join -- the exact fragility that made an earlier revision of this file
    vacuous. This asserts the relationship directly, so it survives that kind
    of drift and fails for an unmistakable reason.
    """
    from src.verification import forced_edge_graph as graph
    maybe = graph.MaybeRef('ptr:record:N', 0)
    assert not isinstance(maybe, graph.Ref)
    assert not isinstance(graph.Ref('ptr:record:N', 0), graph.MaybeRef)


# BOUNDARY GUARD, not a discriminator: the unpatched engine refuses this too,
# for its own reason, so it is not evidence that the mechanism exists. Its job
# is to fail if a later widening starts covering a two-object join.


def test_a_walk_over_two_nodes_still_declines():
    # Two nodes, so the walk can end on either one and the join is of two
    # DISTINCT objects. That needs a set of candidates, which D-20260919-03
    # puts out of scope, and it must keep refusing rather than widening.
    code = (N + ' int f(int x){'
            ' N *a=malloc(sizeof *a); if(a==0) return -1; a->v=1;'
            ' N *b=malloc(sizeof *b); if(b==0){free(a); return -1;} b->v=2; b->next=0; a->next=b;'
            ' N *q=a; while(q!=0 && q->v!=x) q=q->next;'
            ' int r=0; if(q) r=q->v; free(b); free(a); return r;}')
    declines(code, 'unresolved graph alias join')
