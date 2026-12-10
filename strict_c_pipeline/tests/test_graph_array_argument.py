"""Twins for a borrowed numeric/char ARRAY argument at a graph call
boundary: `helper(sorted, len, &head)`, where one parameter borrows a
plain scalar array and another is a graph pointer.

A call whose pointer parameters are ALL numeric already routes to the
base engine's array-effect delegate and proves; a call whose parameters
are all graph pointers already routes through invoke()/execute(). The
MIXED call fell between them -- ineligible for the delegate because of
the graph parameter, and unbindable in execute() because nothing there
knew how to bind an Array -- so it refused with 'uninitialized or
non-scalar read' from the base engine's read(), which accepts only a
Bounds or a Record.

The binding mirrors array_effect_declaration's own: the caller's cells
by value, the element kind matched exactly so no width can be
reinterpreted, const-ness carried through to a real write refusal, and
the final cells written back to the caller's array for a non-const
parameter (which is what makes the borrow observable rather than lost).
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


def prove_counting(code, name='f'):
    """Bounds plus how many borrowed-Array bindings the proof actually made."""
    functions = state.parsed_functions(code)
    proof = state.make_proof(functions)
    with state._RecursionLimit():
        value = proof.call(name, state.full_domain_arguments(proof, name))
    return (value.low, value.high), proof.borrowed_array_bindings


N = 'struct N { int v; struct N *next; };\n'


def test_const_array_argument_beside_a_graph_out_parameter_proves():
    code = N + '''
static int peek(const int *d, size_t len, struct N **head) {
    *head = 0;
    return d[0];
}
int f(int x) {
    int a[2]; a[0] = x % 5; a[1] = 7;
    struct N *head = 0;
    int got = peek(a, 2, &head);
    return got * 10 + a[1];
}
'''
    # d[0] is a[0] in [-4,4]; a[1] is untouched at 7, so the borrow did
    # not disturb the caller's array.
    result, bindings = prove_counting(code)
    assert result == (-33, 47)
    # And the mixed call DID take the new route, exactly once.
    assert bindings == 1


def test_mutable_array_argument_writes_back_to_the_caller():
    code = N + '''
static int bump(int *d, size_t len, struct N **head) {
    *head = 0;
    for (size_t i = 0; i < len; ++i) d[i] += 1;
    return 0;
}
int f(int x) {
    int a[2]; a[0] = x % 5; a[1] = 2;
    struct N *head = 0;
    int c = bump(a, 2, &head);
    return a[0] + a[1] + c;
}
'''
    # a[0] in [-4,4] -> [-3,5]; a[1] 2 -> 3. Without the write-back this
    # would be (-2, 6), so this twin is what pins the write-back itself.
    assert bounds(code) == (0, 8)


def test_write_through_a_const_array_parameter_declines():
    code = N + '''
static int poke_bad(const int *d, size_t len, struct N **head) {
    *head = 0;
    d[0] = 9;
    return d[0];
}
int f(int x) {
    int a[2]; a[0] = x % 3; a[1] = 1;
    struct N *head = 0;
    return poke_bad(a, 2, &head);
}
'''
    with pytest.raises(state.Unsupported, match='write through const array parameter'):
        prove(code)


def test_a_readonly_caller_array_may_be_borrowed_by_a_const_parameter():
    code = N + '''
static int peek(const int *d, size_t len, struct N **head) { *head = 0; return d[1]; }
int f(int x) {
    static const int table[2] = {3, 4};
    struct N *head = 0;
    return peek(table, 2, &head);
}
'''
    assert bounds(code) == (4, 4)


def test_a_readonly_caller_array_refuses_a_mutable_parameter():
    # The "readonly when const" rule and an existing readonly_arrays entry
    # must agree rather than one silently overriding the other.
    code = N + '''
static int bump(int *d, size_t len, struct N **head) { *head = 0; d[0] = 9; return d[1]; }
int f(int x) {
    static const int table[2] = {3, 4};
    struct N *head = 0;
    return bump(table, 2, &head);
}
'''
    with pytest.raises(state.Unsupported, match='discarded const graph array argument'):
        prove(code)


def test_two_array_arguments_naming_the_same_caller_array_decline():
    # Same duplicate-key hazard as the aliased out-parameter case: two
    # bindings onto one caller name write back through one dict key and
    # silently keep only the last, which is unsound rather than imprecise.
    code = N + '''
static int two(int *p, int *q, struct N **head) {
    *head = 0;
    p[0] = 1;
    return q[0];
}
int f(int x) {
    int a[2]; a[0] = x % 3; a[1] = 0;
    struct N *head = 0;
    return two(a, a, &head);
}
'''
    with pytest.raises(state.Unsupported, match='aliased graph array arguments'):
        prove(code)


def test_an_array_argument_of_the_wrong_element_kind_declines():
    code = N + '''
static int peek(const int *d, size_t len, struct N **head) { *head = 0; return d[0]; }
int f(int x) {
    char a[2]; a[0] = 1; a[1] = 2;
    struct N *head = 0;
    return peek(a, 2, &head);
}
'''
    # A deliberate negative: the element kind does not match, so the new
    # binding must NOT capture this argument and it falls through to the
    # generic path, raising exactly what it raised before this mechanism
    # existed. Pinning the message rather than just "something raised" is
    # what makes that meaningful -- a bare raises() here would pass whether
    # or not the binding wrongly captured the argument.
    with pytest.raises(state.Unsupported, match='uninitialized or non-scalar read'):
        prove(code)


def test_an_all_numeric_call_still_proves_unchanged():
    # This pins the ANSWER for an all-numeric call, not the ROUTE. It cannot
    # distinguish the two: the delegate and this binding OVERLAP -- the
    # binding can handle an all-numeric call and produces the same (-1, 7) --
    # so disabling the delegate entirely leaves this test passing. Verified
    # by mutation, not assumed.
    #
    # The route is genuinely protected, just not here: under that same
    # delegate-disabled mutation, test_effect_call_in_condition (x2),
    # test_graph_borrow (x2) and test_v5 (x1) fail. Naming that explicitly
    # so this is not read as evidence for a property it does not establish.
    code = N + '''
static int total(const int *d, size_t len) {
    int s = 0;
    for (size_t i = 0; i < len; ++i) s += d[i];
    return s;
}
int f(int x) {
    struct N node; node.v = 1; node.next = 0;
    int a[2]; a[0] = x % 5; a[1] = 2;
    int t = total(a, 2);
    return t + node.v;
}
'''
    result, bindings = prove_counting(code)
    assert result == (-1, 7)
    # The ROUTE, not just the answer: an all-numeric call must reach the
    # delegate, so this binding must never be constructed for it. Asserting
    # the answer alone cannot establish that -- the binding produces the
    # same (-1, 7) -- which is why the count is here.
    assert bindings == 0


def test_a_cursor_valued_name_can_be_copied_to_a_local():
    # `struct N **tail = head;` inside a callee whose `head` parameter is a
    # borrowed graph-pointer cursor: the cursor IS the value, so copying it
    # names the same location rather than reading through it.
    code = N + '''
static int append(struct N **head, struct N *node) {
    struct N **tail = head;
    while (*tail != 0) tail = &(*tail)->next;
    *tail = node;
    return 0;
}
int f(int x) {
    struct N *node = malloc(sizeof *node);
    if (node == 0) return -1;
    node->v = x % 5; node->next = 0;
    struct N *head = 0;
    int r = append(&head, node);
    int got = (head != 0) ? head->v : 100;
    free(head);
    return got + r;
}
'''
    # append always stores node into the empty list, so head is non-null on
    # every surviving path and the 100 branch is unreachable: got is
    # node->v in [-4,4] and r is 0. The malloc-failure path returns -1,
    # which that interval already covers.
    assert bounds(code) == (-4, 4)


def test_a_borrowed_char_array_keeps_the_portability_refusal():
    # The borrow carries cells and element kind across the call boundary,
    # so the question is whether a write through a borrowed char array
    # still reaches the base engine's portability check rather than
    # bypassing it. It does, because stores go through the base engine's
    # own array_access/assign rather than through convert(). Comparing
    # against an unpatched engine proves nothing here: there the argument
    # never binds at all, so the write is unreachable. The control below
    # is what rules out a rule that simply declines everything.
    out_of_range = N + '''
static int poke(unsigned char *d, size_t len, struct N **head) {
    *head = 0;
    d[0] = 300;
    return d[0];
}
int f(int x) {
    unsigned char a[2]; a[0] = 1; a[1] = 2;
    struct N *head = 0;
    return poke(a, 2, &head);
}
'''
    with pytest.raises(state.Unsupported, match='char conversion outside portable range'):
        prove(out_of_range)
    in_range = out_of_range.replace('d[0] = 300;', 'd[0] = 200;')
    assert bounds(in_range) == (200, 200)


def test_an_out_of_range_value_cannot_be_laundered_through_the_write_back():
    # The write-back is the one place a value crosses back into the
    # caller's own array. An out-of-range store must refuse there too,
    # rather than being admitted on the callee's side and then written
    # home.
    code = N + '''
static int poke(unsigned char *d, size_t len, struct N **head, int v) {
    *head = 0;
    d[0] = v;
    return 0;
}
int f(int x) {
    unsigned char a[2]; a[0] = 1; a[1] = 2;
    struct N *head = 0;
    int r = poke(a, 2, &head, 300);
    return a[0] + r;
}
'''
    with pytest.raises(state.Unsupported, match='char conversion outside portable range'):
        prove(code)
