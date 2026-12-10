"""Twins for routing an effect call written inside an `if` condition.

`if_with_effect` hoists `if (... helper(&x) ...)` into a temporary declaration
and then tests the rewritten condition. It used to run that declaration by
calling `array_effect_declaration` directly, which meant the hoisted call never
passed through `statement()` -- and therefore never reached a subclass that
overrides the declaration dispatch.

That mattered because `GraphProof` does override it: it gates which effect
shapes may reach the numeric interpreter at all (`eligible()`), and it runs the
ones that qualify inside a fresh `StateProof` delegate rather than on itself.
Bypassing that meant one helper was analyzed by two different engines depending
only on where the call was written. A numeric-only helper called in a condition
with live heap in the caller raised `KeyError: '@graph_heap'` -- an escaping
crash rather than an abstention, since `KeyError` is not caught by
`_prove_function_state` and the trailing `except Exception` re-raises it.

Routing the hoisted declaration through `statement()` restores one engine per
call. The invariant these twins pin is not any particular verdict: it is that
moving a call between statement and condition position must not change which
engine analyzes it, so the two positions must agree on the SAME program.
"""
import pytest

from src.verification import forced_edge_state as state
pytestmark = pytest.mark.usefixtures("state_proof_enabled")


def prove(code, name="f"):
    functions = state.parsed_functions(code)
    proof = state.make_proof(functions)
    with state._RecursionLimit():
        return proof.call(name, state.full_domain_arguments(proof, name))


def bounds(code, name="f"):
    value = prove(code, name)
    return (value.low, value.high)


def outcome(code, name="f"):
    """Either proved bounds or the abstention message, for position comparison."""
    try:
        return bounds(code, name)
    except state.Unsupported as error:
        return str(error)


# A record with a pointer field is what selects GraphProof; the helper itself
# is numeric-only, so it is exactly the shape GraphProof delegates.
GRAPH_RECORD = """typedef struct N { int v; struct N *next; } N;
static int bump(int *out, int d) { *out += d; return 0; }
"""

HEAP_LIVE_CONDITION = GRAPH_RECORD + """
int f(int seed) {
    N *node = malloc(sizeof *node);
    if (node == ((void *)0)) return -1;
    node->v = 9;
    int acc = 1;
    if (bump(&acc, 2) != 0) { free(node); return -1; }
    int out = node->v + acc;
    free(node);
    return out;
}
"""

HEAP_LIVE_STATEMENT = GRAPH_RECORD + """
int f(int seed) {
    N *node = malloc(sizeof *node);
    if (node == ((void *)0)) return -1;
    node->v = 9;
    int acc = 1;
    int r = bump(&acc, 2);
    int out = node->v + acc + r;
    free(node);
    return out;
}
"""


def test_effect_call_in_condition_with_live_heap_does_not_escape():
    # Regression: this raised KeyError('@graph_heap') out of the analyzer.
    # -1 is the malloc-failure path; 12 is 9 + (1 + 2) on the success path.
    assert bounds(HEAP_LIVE_CONDITION) == (-1, 12)


def test_condition_and_statement_positions_agree_on_the_same_helper():
    assert outcome(HEAP_LIVE_CONDITION) == outcome(HEAP_LIVE_STATEMENT) == (-1, 12)


LINK_HELPER = """typedef struct N { int v; struct N *next; } N;
static int prepend(N **link, int v) {
    N *node = malloc(sizeof *node);
    if (node == ((void *)0)) return -1;
    node->v = v; node->next = *link; *link = node; return 0;
}
static void freelist(N *h) { while (h != ((void *)0)) { N *nx = h->next; free(h); h = nx; } }
"""

LINK_CONDITION = LINK_HELPER + """
int f(int seed) {
    N *head = ((void *)0);
    if (prepend(&head, 7) != 0) { freelist(head); return -1; }
    int out = head->v;
    freelist(head);
    return out;
}
"""

LINK_STATEMENT = LINK_HELPER + """
int f(int seed) {
    N *head = ((void *)0);
    int r = prepend(&head, 7);
    int out = (r == 0 && head != ((void *)0)) ? head->v : -1;
    freelist(head);
    return out;
}
"""


def test_record_pointer_out_parameter_agrees_in_both_positions():
    # A `N **link` out-parameter used to be outside the numeric interpreter's
    # contract and declined; the condition and statement forms even declined
    # DIFFERENT ways (the condition form reached `array_effect_declaration`
    # and refused there, the statement form refused in the graph proof).
    # GraphProof's own graph-pointer out-parameter mechanism (mirroring the
    # scalar `int *ok` out-parameter one level up the pointer chain) now
    # proves this shape soundly in both positions -- -1 on the allocation
    # failure path, 7 (the value just prepended) on success. The invariant
    # that matters, agreement between the two call positions, is unchanged;
    # only the outcome each position agrees ON has moved from a decline to
    # a proof.
    condition = outcome(LINK_CONDITION)
    statement = outcome(LINK_STATEMENT)
    assert condition == statement == (-1, 7)


def test_an_effect_in_a_condition_still_applies_its_write():
    # Routing through `statement` must not drop the callee's effect: the
    # hoisted call still writes through the borrowed out-parameter.
    code = """static int bump(int *out, int d) { *out += d; return 0; }
int f(int seed) {
    int acc = 4;
    if (bump(&acc, 6) != 0) return -1;
    return acc;
}
"""
    assert bounds(code) == (10, 10)


def test_a_failing_effect_in_a_condition_still_takes_the_true_branch():
    code = """static int probe(int *out, int d) { if (d > 2) return 1; *out = d; return 0; }
int f(int seed) {
    int acc = 0;
    if (probe(&acc, 5) != 0) return 7;
    return acc;
}
"""
    assert bounds(code) == (7, 7)


def test_unsequenced_read_beside_an_effect_call_still_declines():
    # The guard that lives just above the routing change must survive it.
    code = """static int bump(int *out, int d) { *out += d; return 0; }
int f(int seed) {
    int acc = 1;
    if (bump(&acc, 2) != acc) return -1;
    return acc;
}
"""
    with pytest.raises(state.Unsupported):
        prove(code)
